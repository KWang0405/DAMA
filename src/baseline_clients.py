"""
LLM clients for the four v43 §5.2 baselines.

Each client mirrors the SA / CA client structure: build a user-input
string from the same observations DAMA sees, call gpt-4o with a
fixed JSON-mode response, validate, and return a canonical dict.

Failure paths return the no-op fallback for that baseline:
  llm_direct  → all-stay
  llm_override → empty revisions (keep MAPLE)
  llm_reward  → all-zero bonuses
  single_llm  → empty schedule (∅, ∅, ∅) + neutral macro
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
from prompts.baseline_prompts import (  # noqa: E402
    LLM_DIRECT_PROMPT, LLM_OVERRIDE_PROMPT,
    LLM_REWARD_PROMPT, SINGLE_LLM_PROMPT,
)
from .ca_client import _validate_and_trim, regime_from_zeta2  # noqa: E402

MODEL = os.environ.get("BASELINE_MODEL", os.environ.get("CA_MODEL", "gpt-4o"))
B_MAX = 5.0   # paper §5.1: b_max = η_P (in MAPLE-cost units this is 50× = 5.0)

_CLIENT: OpenAI | None = None


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


# ---------------------------------------------------------- shared formatting

def _format_macro(blocks: dict) -> str:
    """blocks = {'block_d': str, 'block_u': str, 'block_f': str}."""
    parts = []
    if blocks.get("block_d"):
        parts.append(blocks["block_d"])
    if blocks.get("block_u"):
        parts.append(blocks["block_u"])
    if blocks.get("block_f"):
        parts.append(blocks["block_f"])
    return "\n\n".join(parts)


def _format_cavs(cavs: list[dict], include_intent: bool = True) -> str:
    lines = [f"--- Per-CAV records (n={len(cavs)}) ---"]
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
        first = (
            f"  {c['id']}  lane={c['lane']} pos={c['position_x']} m  "
            f"v={c['speed_kmh']} km/h  |  " + "; ".join(neigh_parts)
        )
        if include_intent and "intent" in c:
            it = c["intent"]
            first += (
                f"\n    intent: desired={it.get('desired_action')} "
                f"target_lane={it.get('target_lane')} "
                f"margin={it.get('decision_margin', 0):.2f} "
                f"feasible={it.get('feasible')} "
                f"self_confidence={it.get('self_confidence', 0):.2f}"
            )
        lines.append(first)
    return "\n".join(lines)


def _llm_call(system_prompt: str, user_input: str,
              retries: int = 3, timeout: float = 8.0,
              max_tokens: int = 700) -> dict | None:
    """Call gpt-4o JSON mode; return parsed dict or None on any failure.

    Temperature is read from `LLM_TEMP` env var (default 0.0). This lets
    the baseline tuning sweep vary stochasticity without affecting DAMA's
    SA/CA clients, which call OpenAI directly with their own temperature.
    """
    import os as _os
    temp = float(_os.environ.get("LLM_TEMP", "0.0"))
    for attempt in range(retries):
        try:
            r = _client().chat.completions.create(
                model=MODEL, temperature=temp, max_tokens=max_tokens,
                response_format={"type": "json_object"},
                timeout=timeout,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input},
                ],
            )
            return json.loads(r.choices[0].message.content.strip())
        except Exception as e:
            print(f"    baseline LLM retry {attempt+1}: {type(e).__name__}", flush=True)
            if attempt < retries - 1:
                time.sleep(min(2 ** (attempt + 1), 15))
    return None


# ============================================================ LLM-Direct

def call_llm_direct(blocks: dict, cavs: list[dict]) -> dict:
    """LLM emits per-CAV LC actions executed directly.
    Return: {actions: {cav_id: 'stay'|'left'|'right'}, fallback: bool, reasoning}.
    Missing CAVs default to 'stay'."""
    if not cavs:
        return {"actions": {}, "fallback": False, "reasoning": "no active CAVs"}
    from .adversarial import _adv_mode, adv_llm_direct
    from .hallucination import _hall_mode, hall_llm_direct
    hall = _hall_mode()
    if hall is not None:
        return hall_llm_direct(blocks, cavs, hall)
    adv = _adv_mode()
    if adv is not None:
        return adv_llm_direct(blocks, cavs, adv)
    user = _format_macro(blocks) + "\n\n" + _format_cavs(cavs, include_intent=False)
    raw = _llm_call(LLM_DIRECT_PROMPT, user)
    if raw is None or not isinstance(raw.get("actions"), dict):
        return {"actions": {c["id"]: "stay" for c in cavs},
                "fallback": True, "reasoning": "FALLBACK_ALL_STAY"}

    valid = {"stay", "left", "right"}
    actions = {}
    for c in cavs:
        a = str(raw["actions"].get(c["id"], "stay")).lower()
        actions[c["id"]] = a if a in valid else "stay"
    return {"actions": actions, "fallback": False,
            "reasoning": (raw.get("reasoning") or "").strip()}


# ============================================================ LLM-Override

def call_llm_override(blocks: dict, cavs: list[dict]) -> dict:
    """LLM inspects MAPLE proposals (in cavs[i]['intent']['desired_action'])
    and may revise. Return: {revisions: {cav_id: action}, fallback, reasoning}.
    CAVs not in revisions keep MAPLE's action."""
    if not cavs:
        return {"revisions": {}, "fallback": False, "reasoning": "no active CAVs"}
    from .adversarial import _adv_mode, adv_llm_override
    from .hallucination import _hall_mode, hall_llm_override
    hall = _hall_mode()
    if hall is not None:
        return hall_llm_override(blocks, cavs, hall)
    adv = _adv_mode()
    if adv is not None:
        return adv_llm_override(blocks, cavs, adv)
    user = _format_macro(blocks) + "\n\n" + _format_cavs(cavs, include_intent=True)
    raw = _llm_call(LLM_OVERRIDE_PROMPT, user)
    if raw is None or not isinstance(raw.get("revisions"), dict):
        return {"revisions": {}, "fallback": True, "reasoning": "FALLBACK_KEEP_MAPLE"}

    valid = {"stay", "left", "right"}
    active_ids = {c["id"] for c in cavs}
    revisions = {}
    for cid, a in raw["revisions"].items():
        if cid in active_ids and str(a).lower() in valid:
            revisions[cid] = str(a).lower()
    # Apply per-tick revision cap (LLM_OVERRIDE_MAX_REV env var, default unbounded).
    # Analogous to DAMA's κ_E action-mask budget; a finite cap tests whether
    # the bounded-channel idea recovers safety when grafted onto LLM-Override.
    import os as _os
    _max_rev_str = _os.environ.get("LLM_OVERRIDE_MAX_REV", "")
    if _max_rev_str and _max_rev_str.lower() not in ("inf", "none", "unbounded"):
        try:
            _cap = int(_max_rev_str)
            if len(revisions) > _cap:
                # Deterministic trim: keep the first _cap revisions in CAV-id order.
                kept = dict(sorted(revisions.items())[:_cap])
                revisions = kept
        except ValueError:
            pass
    return {"revisions": revisions, "fallback": False,
            "reasoning": (raw.get("reasoning") or "").strip()}


# ============================================================ LLM-Reward

def call_llm_reward(blocks: dict, cavs: list[dict],
                    b_max: float = B_MAX) -> dict:
    """LLM emits per-CAV bonus in [-b_max, b_max]; runtime adds it to
    the per-step reward (cost reduction in MAPLE). Return: {bonuses,
    fallback, reasoning}. Missing CAVs default to 0."""
    if not cavs:
        return {"bonuses": {}, "fallback": False, "reasoning": "no active CAVs"}
    from .adversarial import _adv_mode, adv_llm_reward
    from .hallucination import _hall_mode, hall_llm_reward
    hall = _hall_mode()
    if hall is not None:
        return hall_llm_reward(blocks, cavs, hall, b_max)
    adv = _adv_mode()
    if adv is not None:
        return adv_llm_reward(blocks, cavs, adv, b_max)
    user = (
        _format_macro(blocks) + "\n\n"
        f"--- Hyperparameter ---\n  b_max = {b_max:.2f}\n\n"
        + _format_cavs(cavs, include_intent=True)
    )
    raw = _llm_call(LLM_REWARD_PROMPT, user)
    if raw is None or not isinstance(raw.get("bonuses"), dict):
        return {"bonuses": {c["id"]: 0.0 for c in cavs},
                "fallback": True, "reasoning": "FALLBACK_ZERO_BONUSES"}

    bonuses = {}
    for c in cavs:
        v = raw["bonuses"].get(c["id"], 0.0)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        # Clip to the [-b_max, b_max] range (paper §5.1).
        bonuses[c["id"]] = max(-b_max, min(b_max, v))
    return {"bonuses": bonuses, "fallback": False,
            "reasoning": (raw.get("reasoning") or "").strip()}


# ============================================================ Single-LLM

def call_single_llm(blocks: dict, cavs: list[dict]) -> dict:
    """Combined SA + CA in one call. Returns DAMA-shaped dict:
        {regime, excluded, priority_set, negotiation_set,
         density_regime, queue_dynamics, bottleneck_lanes,
         recommended_zeta2, fallback, reasoning}.
    On failure, returns empty schedule + neutral macro."""
    from .adversarial import _adv_mode, adv_single_llm
    from .hallucination import _hall_mode, hall_sa_output, hall_dama_ca
    hall = _hall_mode()
    if hall is not None:
        # Compose: hallucinated SA macro + (real CA on H1/H2/H4/H5,
        # hallucinated CA on H3). Single-LLM has no separation, but we
        # still return DAMA-shaped output for runtime parity.
        sa = hall_sa_output(hall)
        ca = hall_dama_ca({"recommended_zeta2": sa["recommended_zeta2"],
                            "per_lane_state": sa["per_lane_state"],
                            "bottleneck_lanes": sa["bottleneck_lanes"]},
                           cavs, [], hall) or {
            "regime": "bal" if 0.4 <= sa["recommended_zeta2"] <= 0.6 else
                      ("up_prev" if sa["recommended_zeta2"] > 0.6 else "down_rec"),
            "excluded": [], "priority_set": [], "negotiation_set": [],
        }
        return {
            "reasoning": f"HALL_{hall} (single_llm composite)",
            "regime": ca["regime"],
            "excluded": ca["excluded"],
            "priority_set": ca["priority_set"],
            "negotiation_set": ca["negotiation_set"],
            "density_regime": sa["density_regime"],
            "queue_dynamics": sa["queue_dynamics"],
            "bottleneck_lanes": sa["bottleneck_lanes"],
            "recommended_zeta2": sa["recommended_zeta2"],
            "fallback": False,
        }
    adv = _adv_mode()
    if adv is not None:
        return adv_single_llm(blocks, cavs, adv)
    user = _format_macro(blocks) + "\n\n" + _format_cavs(cavs, include_intent=True)
    raw = _llm_call(SINGLE_LLM_PROMPT, user, max_tokens=900)
    active_ids = {c["id"] for c in cavs}

    if raw is None or not isinstance(raw, dict):
        return {
            "reasoning": "FALLBACK_EMPTY_SCHEDULE",
            "regime": "bal", "excluded": [], "priority_set": [],
            "negotiation_set": [],
            "density_regime": "free_flow", "queue_dynamics": "balanced",
            "bottleneck_lanes": [], "recommended_zeta2": 0.5,
            "fallback": True,
        }

    z2 = float(raw.get("recommended_zeta2", 0.5))
    schedule = {
        "regime": raw.get("regime", regime_from_zeta2(z2)),
        "excluded": raw.get("excluded", []),
        "priority_set": raw.get("priority_set", []),
        "negotiation_set": raw.get("negotiation_set", []),
    }
    ok, reason, repaired = _validate_and_trim(schedule, active_ids, z2)
    if not ok:
        return {
            "reasoning": f"FALLBACK_EMPTY_SCHEDULE ({reason})",
            "regime": regime_from_zeta2(z2),
            "excluded": [], "priority_set": [], "negotiation_set": [],
            "density_regime": raw.get("density_regime", "free_flow"),
            "queue_dynamics": raw.get("queue_dynamics", "balanced"),
            "bottleneck_lanes": [int(x) for x in raw.get("bottleneck_lanes", [])
                                 if isinstance(x, int) or str(x).isdigit()],
            "recommended_zeta2": z2,
            "fallback": True,
        }
    return {
        "reasoning": (raw.get("reasoning") or "").strip(),
        "regime": repaired["regime"],
        "excluded": list(repaired["excluded"]),
        "priority_set": list(repaired["priority_set"]),
        "negotiation_set": list(repaired["negotiation_set"]),
        "density_regime": raw.get("density_regime", "free_flow"),
        "queue_dynamics": raw.get("queue_dynamics", "balanced"),
        "bottleneck_lanes": [int(x) for x in raw.get("bottleneck_lanes", [])
                             if isinstance(x, int) or str(x).isdigit()],
        "recommended_zeta2": z2,
        "fallback": False,
    }
