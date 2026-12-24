"""
Control Agent client (v43).

Consumes SA's macro-state y_k, the per-CAV intent records {χ_i}
(produced by intent.py as Π's side-output), and the CA decision
history. Returns the 3-set coordination schedule:

    {reasoning, regime, excluded, priority_set, negotiation_set, fallback}

Hard validation rules (paper §3.6 output module):
  - excluded, priority_set, negotiation_set pairwise disjoint
  - all subsets of the active CAV set
  - regime consistent with ζ_2 thresholds
  - |excluded| ≤ κ_E · |active|, κ_E = 0.20

Soft repairs (in-place trim, no full fallback):
  - drop unknown ids from any set
  - resolve overlap by precedence: excluded > priority > negotiation
  - trim excluded to the κ_E cap (preserve LLM ordering)

Hard violations (schema invalid, regime mismatch) trigger empty-schedule
fallback (∅, ∅, ∅) per paper, but we *also* return the deterministic
gate's output as `det_fallback` for diagnostic comparison. The runtime
chooses which to apply (paper-faithful default: empty).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(PROJECT_ROOT))
from prompts.ca_prompts_v49 import CA_PROMPT_V49 as CA_PROMPT  # noqa: E402

from .smm_gate import call_ca_det, KAPPA_E  # noqa: E402

MODEL = os.environ.get("CA_MODEL", "gpt-4o")

_CLIENT: OpenAI | None = None


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


def regime_from_zeta2(zeta2: float) -> str:
    if zeta2 > 0.60:
        return "up_prev"
    if zeta2 < 0.40:
        return "down_rec"
    return "bal"


# ---------------------------------------------------------- prompt formatting

def _format_sa_state(y: dict) -> str:
    lines = [
        "--- SA macro-state (y_k) ---",
        f"  congestion_stage : {y['legacy_stage']}",
        f"  bottleneck_lanes : {y['bottleneck_lanes']}",
        f"  zeta2            : {y['recommended_zeta2']:.2f}",
    ]
    per_lane = y.get("per_lane_state") or []
    if per_lane:
        lines.append("  per_lane_state   :")
        for entry in per_lane:
            lines.append(
                f"    lane {entry.get('lane', '?')}: "
                f"regime={entry.get('regime', '?')}, "
                f"dynamics={entry.get('dynamics', '?')}, "
                f"role={entry.get('role', '?')}"
            )
    else:
        lines.append("  per_lane_state   : (unavailable; reason at most-recent SA call)")
    return "\n".join(lines) + "\n"


def _format_cavs(cavs: list[dict]) -> str:
    """Each chi carries spatial fields + intent block (intent.py output)."""
    lines = [f"--- Per-CAV intent records (n={len(cavs)}) ---"]
    for c in cavs:
        neigh_parts = []
        for dl in (-1, 0, 1):
            n = c["neighbourhood"].get(dl) if dl in c["neighbourhood"] else c["neighbourhood"].get(str(dl))
            if n is None:
                neigh_parts.append(f"dl={dl:+d}: null")
            else:
                neigh_parts.append(
                    f"dl={dl:+d}: speed={n['mean_speed_loc']} km/h, "
                    f"density={n['density_loc']} veh/km, gap={n['forward_gap']} m"
                )
        intent = c.get("intent", {})
        intent_str = (
            f"intent: desired={intent.get('desired_action')} "
            f"target_lane={intent.get('target_lane')} "
            f"margin={intent.get('decision_margin', 0):.2f} "
            f"feasible={intent.get('feasible')} "
            f"self_confidence={intent.get('self_confidence', 0):.2f}"
        )
        lines.append(
            f"  {c['id']}  lane={c['lane']} pos={c['position_x']} m  "
            f"v={c['speed_kmh']} km/h  |  " + "; ".join(neigh_parts) + "\n"
            f"    {intent_str}"
        )
    return "\n".join(lines)


def _format_history(ca_hist: list[dict]) -> str:
    if not ca_hist:
        return "--- CA history ---\n  [] (no history)"
    lines = ["--- CA history (H=3, most-recent first) ---"]
    for idx, h in enumerate(ca_hist[:3]):
        lines.append(
            f"  index {idx} (k-{idx+1}): "
            f"prev_regime={h.get('prev_regime','?')}, "
            f"prev_excluded_frac={h.get('prev_excluded_frac', 0):.2f}, "
            f"prev_priority_frac={h.get('prev_priority_frac', 0):.2f}, "
            f"prev_negotiation_frac={h.get('prev_negotiation_frac', 0):.2f}"
        )
    return "\n".join(lines)


def build_user_input(y_sa: dict, cavs: list[dict], ca_hist: list[dict]) -> str:
    return "\n\n".join([
        _format_sa_state(y_sa),
        _format_cavs(cavs),
        _format_history(ca_hist),
    ])


# -------------------------------------------------------------- validation

def _validate_and_trim(result: dict, active_ids: set[str], zeta2: float) -> tuple[bool, str, dict]:
    """Validate v43 CA output and repair soft violations in place.

    Returns (ok, reason, repaired). ok=False ⇒ hard violation, caller
    must apply the empty-schedule fallback.
    """
    if not isinstance(result, dict):
        return False, "not a dict", result
    if result.get("regime") not in ("up_prev", "down_rec", "bal"):
        return False, "bad regime", result
    if result["regime"] != regime_from_zeta2(zeta2):
        return False, "regime mismatches zeta2", result

    excl = result.get("excluded", [])
    prio = result.get("priority_set", [])
    nego = result.get("negotiation_set", [])
    if not (isinstance(excl, list) and isinstance(prio, list) and isinstance(nego, list)):
        return False, "E/P/N must be lists", result

    # Drop unknown ids; preserve LLM ordering.
    excl = [x for x in excl if x in active_ids]
    prio = [x for x in prio if x in active_ids]
    nego = [x for x in nego if x in active_ids]

    # Resolve overlap by precedence: E > P > N. (E is a hard veto, so it
    # dominates; P beats N because it's the strictly higher-bonus
    # incentive.)
    excl_set = set(excl)
    prio = [x for x in prio if x not in excl_set]
    prio_set = set(prio)
    nego = [x for x in nego if x not in excl_set and x not in prio_set]

    # κ_E cap on |E_k|.
    if active_ids:
        cap = max(0, int(KAPPA_E * len(active_ids)))
        if len(excl) > cap:
            excl = excl[:cap]

    result["excluded"] = excl
    result["priority_set"] = prio
    result["negotiation_set"] = nego
    return True, "ok", result


# -------------------------------------------------------------- LLM call

def call_ca(y_sa: dict, cavs: list[dict], ca_hist: list[dict],
            memory_block: str | None = None,
            retries: int = 3, timeout: float | None = None) -> dict:
    """v49 LLM CA. Returns:
        {reasoning, regime, excluded, priority_set, negotiation_set, fallback}

    `memory_block`: optional Block H rendered by `memory.format_memory_block`.
                    If provided, appended to user_input so CA can cross-check
                    current schedule against past reflections.
    On hard schema/regime failure: returns the empty-schedule fallback
    (paper-faithful) but preserves the deterministic gate's output
    under `det_shadow` for offline analysis.

    If env var ADV_MODE is set, the LLM call is replaced by an adversarial
    driver. No API call, no retries.
    """
    # Hallucination drivers (H1-H5): H3 produces a hallucinated CA
    # schedule; H1/H2/H4/H5 only target SA, so when CA fires under
    # those modes we fall through to the real LLM call (the SA's
    # hallucinated Mk is what they react to).
    from .hallucination import _hall_mode, hall_dama_ca
    hall = _hall_mode()
    if hall is not None:
        # hall_dama_ca always returns a dict in the v49 design:
        # H3 -> mis-targeted schedule; H1/H2/H4/H5 -> deterministic
        # gate on hallucinated Mk (zero API calls, comparable to A1-A5).
        hout = hall_dama_ca(y_sa, cavs, ca_hist, hall)
        ok, reason, repaired = _validate_and_trim(
            {"regime": hout["regime"], "excluded": hout["excluded"],
             "priority_set": hout["priority_set"],
             "negotiation_set": hout["negotiation_set"]},
            {c["id"] for c in cavs}, y_sa["recommended_zeta2"],
        )
        if ok:
            return {"reasoning": hout["reasoning"],
                    "regime": repaired["regime"],
                    "excluded": list(repaired["excluded"]),
                    "priority_set": list(repaired["priority_set"]),
                    "negotiation_set": list(repaired["negotiation_set"]),
                    "fallback": hout.get("fallback", False)}
        return {"reasoning": f"HALL_FALLBACK ({reason})",
                "regime": regime_from_zeta2(y_sa["recommended_zeta2"]),
                "excluded": [], "priority_set": [], "negotiation_set": [],
                "fallback": True}
    from .adversarial import _adv_mode, adv_dama_ca
    adv = _adv_mode()
    if adv is not None:
        out = adv_dama_ca(y_sa, cavs, ca_hist, adv)
        # Re-validate via the same trim path so disjointness/ cap rules
        # still hold; adversarial outputs are crafted within the budget
        # but defensive trim is cheap insurance.
        ok, reason, repaired = _validate_and_trim(
            {"regime": out["regime"], "excluded": out["excluded"],
             "priority_set": out["priority_set"],
             "negotiation_set": out["negotiation_set"]},
            {c["id"] for c in cavs}, y_sa["recommended_zeta2"],
        )
        if not ok:
            return {"reasoning": f"ADV_FALLBACK ({reason})",
                    "regime": regime_from_zeta2(y_sa["recommended_zeta2"]),
                    "excluded": [], "priority_set": [], "negotiation_set": [],
                    "fallback": True}
        return {"reasoning": out["reasoning"],
                "regime": repaired["regime"],
                "excluded": list(repaired["excluded"]),
                "priority_set": list(repaired["priority_set"]),
                "negotiation_set": list(repaired["negotiation_set"]),
                "fallback": out.get("fallback", False)}

    active_ids = {c["id"] for c in cavs}
    if not active_ids:
        return {
            "reasoning": "no active CAVs",
            "regime": regime_from_zeta2(y_sa["recommended_zeta2"]),
            "excluded": [],
            "priority_set": [],
            "negotiation_set": [],
            "fallback": False,
        }

    user_input = build_user_input(y_sa, cavs, ca_hist)
    if memory_block:
        user_input = user_input + "\n\n" + memory_block

    for attempt in range(retries):
        try:
            kwargs = dict(
                model=MODEL, temperature=0, max_tokens=600,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": CA_PROMPT},
                    {"role": "user", "content": user_input},
                ],
            )
            if timeout is not None:
                kwargs["timeout"] = timeout
            r = _client().chat.completions.create(**kwargs)
            result = json.loads(r.choices[0].message.content.strip())
            ok, reason, repaired = _validate_and_trim(result, active_ids, y_sa["recommended_zeta2"])
            if ok:
                return {
                    "reasoning": (repaired.get("reasoning") or "").strip(),
                    "regime": repaired["regime"],
                    "excluded": list(repaired.get("excluded", [])),
                    "priority_set": list(repaired.get("priority_set", [])),
                    "negotiation_set": list(repaired.get("negotiation_set", [])),
                    "fallback": False,
                }
            print(f"    CA validation failed: {reason}", flush=True)
        except Exception as e:
            print(f"    CA retry {attempt+1}: {type(e).__name__}", flush=True)
            if attempt < retries - 1:
                time.sleep(min(2 ** (attempt + 1), 30))

    # Paper-faithful empty-schedule fallback.
    det_shadow = call_ca_det(y_sa, cavs, ca_hist)
    return {
        "reasoning": "FALLBACK_EMPTY (paper §3.6); det_shadow recorded for diagnostics",
        "regime": regime_from_zeta2(y_sa["recommended_zeta2"]),
        "excluded": [],
        "priority_set": [],
        "negotiation_set": [],
        "fallback": True,
        "det_shadow": det_shadow,
    }
