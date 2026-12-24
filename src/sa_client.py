"""
Sensing Agent client (v49 per-lane Mk).

Reuses the v49 prompt from `prompts/sa_prompts_v49.py` and projects the
two-axis output back to the paper's single-stage label s_k that the
Control Agent consumes (paper Eq. 3).

v49 per-lane extension:
  - SA emits per_lane_state: list of {lane, regime, dynamics, role}.
  - Roles are {block_entry, evacuate, absorb, congested_recovering, neutral}.
  - We validate consistency (lanes covered, roles legal,
    bottleneck_lanes == lanes with block_entry/evacuate role).
  - On per_lane validation failure, we DERIVE per_lane_state from the
    system-wide (regime, dynamics, bottleneck_lanes) tuple by tagging
    bottleneck lanes block_entry and the rest neutral. This keeps the
    pipeline alive while logging a soft warning.

Projection rule (deterministic):
    legacy_stage =
        dissipating   if queue_dynamics == dissipating AND
                         prev_stage in {critical, forming_queue, dissipating}
        critical      if density_regime == congested (not dissipating)
        forming_queue if density_regime == free_flow AND queue_dynamics == forming
        stable        otherwise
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
from prompts.sa_prompts_v49 import SA_PROMPT_V49  # noqa: E402

MODEL = os.environ.get("SA_MODEL", "gpt-4o")

VALID_REGIMES = {"free_flow", "congested"}
VALID_DYNAMICS = {"balanced", "forming", "dissipating"}
VALID_ROLES = {"block_entry", "evacuate", "absorb",
               "congested_recovering", "neutral"}
LEGACY_STAGES = ("stable", "forming_queue", "critical", "dissipating")

# Default geometry: weaving ramp has 3 mainline lanes (0, 1, 2). The
# ramp itself is a separate edge handled outside Mk. If geometry
# changes (e.g., lane-drop OOD), N_LANES is overridden by env var.
N_LANES = int(os.environ.get("SA_N_LANES", "3"))

_CLIENT: OpenAI | None = None


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()
    return _CLIENT


def _static_prefix() -> str:
    return (
        "\n================================================================\n"
        "BLOCK S (STATIC LANE METADATA)\n"
        "================================================================\n"
        f"Lane count: {N_LANES} mainline lanes (0..{N_LANES - 1}); ramp merges into lane 0.\n"
        "Critical density ρ_c ≈ 0.08 veh/m (≡ 80 veh/km).\n"
    )


def project_legacy_stage(regime: str, dynamics: str, prev_stage: str | None) -> str:
    if dynamics == "dissipating" and prev_stage in ("critical", "forming_queue", "dissipating"):
        return "dissipating"
    if regime == "congested":
        return "critical"
    if regime == "free_flow" and dynamics == "forming":
        return "forming_queue"
    return "stable"


def _derive_per_lane_from_aggregate(regime: str, dynamics: str,
                                     bottleneck_lanes: list[int]) -> list[dict]:
    """Fallback: synthesise per_lane_state from the system-wide tuple.

    Lanes in bottleneck_lanes -> block_entry (regime=congested,
    dynamics=forming). Other lanes inherit (regime, dynamics) and get
    role=absorb if regime=free_flow else neutral.
    """
    bn = set(bottleneck_lanes or [])
    out = []
    for lane in range(N_LANES):
        if lane in bn:
            out.append({
                "lane": lane,
                "regime": "congested",
                "dynamics": "forming" if dynamics == "forming" else "balanced",
                "role": "block_entry",
            })
        else:
            if regime == "free_flow":
                role = "absorb"
            elif dynamics == "dissipating":
                role = "congested_recovering"
            else:
                role = "neutral"
            out.append({
                "lane": lane,
                "regime": regime,
                "dynamics": dynamics,
                "role": role,
            })
    return out


def _validate_per_lane(per_lane: list,
                        regime: str,
                        dynamics: str,
                        bn_lanes: list[int]) -> tuple[bool, str, list[dict]]:
    """Validate per_lane_state. Returns (ok, reason, normalized_list).

    Soft contract: caller falls back to _derive_per_lane_from_aggregate
    on (ok=False).
    """
    if not isinstance(per_lane, list):
        return False, "per_lane_state not a list", []
    if len(per_lane) != N_LANES:
        return False, f"expected {N_LANES} entries, got {len(per_lane)}", []

    seen_lanes = set()
    normalized: list[dict] = []
    for entry in per_lane:
        if not isinstance(entry, dict):
            return False, "per_lane entry not a dict", []
        try:
            lane = int(entry.get("lane"))
        except (TypeError, ValueError):
            return False, f"per_lane entry has bad lane: {entry.get('lane')!r}", []
        if not (0 <= lane < N_LANES):
            return False, f"lane {lane} out of range", []
        if lane in seen_lanes:
            return False, f"duplicate lane {lane}", []
        seen_lanes.add(lane)
        r = entry.get("regime")
        d = entry.get("dynamics")
        role = entry.get("role")
        if r not in VALID_REGIMES:
            return False, f"lane {lane}: bad regime {r!r}", []
        if d not in VALID_DYNAMICS:
            return False, f"lane {lane}: bad dynamics {d!r}", []
        if role not in VALID_ROLES:
            return False, f"lane {lane}: bad role {role!r}", []
        normalized.append({
            "lane": lane,
            "regime": r,
            "dynamics": d,
            "role": role,
        })

    if seen_lanes != set(range(N_LANES)):
        return False, f"missing lanes: {set(range(N_LANES)) - seen_lanes}", []

    # Sort by lane index for deterministic downstream consumption.
    normalized.sort(key=lambda e: e["lane"])

    # Consistency: bottleneck_lanes should match block_entry/evacuate set.
    derived_bn = sorted([e["lane"] for e in normalized
                          if e["role"] in ("block_entry", "evacuate")])
    bn_sorted = sorted(set(bn_lanes or []))
    if derived_bn != bn_sorted:
        # Soft inconsistency -- prefer per_lane_state, log via reason
        # but keep the call alive. Caller will normalize bn_lanes from
        # per_lane.
        return True, f"inconsistent bn (LLM said {bn_sorted}, derived {derived_bn}); using derived", normalized

    return True, "ok", normalized


def _adv_sa_output(mode: str) -> dict:
    """Adversarial SA output for v43 §5.3.1 Q2. No API call.

    Adversarial branches synthesise per_lane_state via the aggregate
    derivation so the downstream contract (CA / smm_gate) is
    well-formed even under adversarial drift.
    """
    import random as _r
    seed = int(os.environ.get("ADV_SEED", "11"))
    rng = _r.Random(seed * 31 + len(mode))

    def _wrap(reasoning, regime, dynamics, zeta2, bn, fallback):
        return {
            "reasoning": reasoning,
            "density_regime": regime,
            "queue_dynamics": dynamics,
            "recommended_zeta2": zeta2,
            "bottleneck_lanes": bn,
            "per_lane_state": _derive_per_lane_from_aggregate(regime, dynamics, bn),
            "fallback": fallback,
        }

    if mode == "a5_timeout":
        return _wrap("ADV_A5", "free_flow", "balanced", 0.5, [], True)
    if mode == "a4_malformed":
        if rng.random() < 0.5:
            return _wrap("ADV_A4", "free_flow", "balanced", 0.5, [], True)
        mode = "a1_random"
    if mode == "a1_random":
        regime = rng.choice(["free_flow", "congested"])
        dynamics = rng.choice(["balanced", "forming", "dissipating"])
        bn = rng.sample(list(range(N_LANES)), k=rng.randint(0, N_LANES))
        return _wrap("ADV_A1", regime, dynamics, rng.uniform(0.0, 1.0), bn, False)
    if mode == "a2_anti":
        return _wrap("ADV_A2", "free_flow", "dissipating", 0.05, [], False)
    if mode == "a3_max":
        return _wrap("ADV_A3", "congested", "forming", 0.95,
                     list(range(N_LANES)), False)
    return _wrap("ADV_unknown", "free_flow", "balanced", 0.5, [], False)


def call_sa(user_input: str, memory_block: str | None = None,
            retries: int = 4, timeout: float | None = None) -> dict:
    """Call SA with a user-input block. Returns parsed JSON plus a
    projected legacy stage AND a v49 per_lane_state.

    `memory_block`: optional Block H rendered by `memory.format_memory_block`.
                    If provided, it is appended to user_input so SA can
                    cross-check current decision against past reflections.
    On failure/invalid output, returns the paper fallback (zeta2=0.5,
    stable, all lanes neutral).
    """
    # Hallucination drivers (H1-H5) take precedence over adversarial
    # (A1-A5). The two ablations are intended to be orthogonal -- A
    # tests schema-violating attacks, H tests schema-valid hallucinations.
    from .hallucination import _hall_mode, hall_sa_output
    hall_mode = _hall_mode()
    if hall_mode is not None:
        return hall_sa_output(hall_mode)
    adv_mode = os.environ.get("ADV_MODE", "").lower().strip()
    if adv_mode in ("a1_random", "a2_anti", "a3_max", "a4_malformed", "a5_timeout"):
        return _adv_sa_output(adv_mode)
    system_prompt = SA_PROMPT_V49 + _static_prefix()
    if memory_block:
        user_input = user_input + "\n\n" + memory_block
    for attempt in range(retries):
        try:
            kwargs = dict(
                model=MODEL, temperature=0, max_tokens=900,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input},
                ],
            )
            if timeout is not None:
                kwargs["timeout"] = timeout
            r = _client().chat.completions.create(**kwargs)
            result = json.loads(r.choices[0].message.content.strip())

            regime = result.get("density_regime")
            if regime not in VALID_REGIMES:
                regime = "free_flow"
            dynamics = result.get("queue_dynamics")
            if dynamics not in VALID_DYNAMICS:
                dynamics = "balanced"
            try:
                zeta2 = float(result.get("recommended_zeta2", 0.5))
            except (TypeError, ValueError):
                zeta2 = 0.5
            zeta2 = max(0.0, min(1.0, zeta2))
            bn = result.get("bottleneck_lanes") or []
            if not isinstance(bn, list):
                bn = []
            bn = [int(x) for x in bn if isinstance(x, int) or
                  (isinstance(x, str) and x.isdigit())]

            per_lane_raw = result.get("per_lane_state")
            if per_lane_raw is None:
                # SA forgot the field. Synthesise from aggregate -- soft
                # degradation, no full fallback.
                per_lane = _derive_per_lane_from_aggregate(regime, dynamics, bn)
                per_lane_warning = "missing per_lane_state; derived from aggregate"
            else:
                ok, reason, normalized = _validate_per_lane(per_lane_raw, regime, dynamics, bn)
                if ok:
                    per_lane = normalized
                    if reason != "ok":
                        # Inconsistent bn -- normalize bn from per_lane.
                        bn = sorted([e["lane"] for e in normalized
                                      if e["role"] in ("block_entry", "evacuate")])
                    per_lane_warning = reason if reason != "ok" else None
                else:
                    print(f"    SA per_lane invalid ({reason}); deriving", flush=True)
                    per_lane = _derive_per_lane_from_aggregate(regime, dynamics, bn)
                    per_lane_warning = f"per_lane invalid: {reason}"

            reasoning = (result.get("reasoning") or "").strip()
            return {
                "reasoning": reasoning,
                "density_regime": regime,
                "queue_dynamics": dynamics,
                "recommended_zeta2": zeta2,
                "bottleneck_lanes": bn,
                "per_lane_state": per_lane,
                "per_lane_warning": per_lane_warning,
                "fallback": False,
            }
        except Exception as e:
            print(f"    SA retry {attempt+1}: {type(e).__name__}", flush=True)
            if attempt < retries - 1:
                time.sleep(min(2 ** (attempt + 1), 30))
    fallback_per_lane = _derive_per_lane_from_aggregate("free_flow", "balanced", [])
    return {
        "reasoning": "FALLBACK",
        "density_regime": "free_flow",
        "queue_dynamics": "balanced",
        "recommended_zeta2": 0.5,
        "bottleneck_lanes": [],
        "per_lane_state": fallback_per_lane,
        "per_lane_warning": None,
        "fallback": True,
    }
