"""
Hallucination drivers (v49 §5.3.x extension).

Where A1-A5 (in adversarial.py) test schema-violating / budget-saturating
attacks that schema validation + fallback can detect, H1-H5 test
SCHEMA-VALID BUT FACTUALLY WRONG outputs -- the realistic hallucination
failure mode.

Five settings, applied identically to DAMA and the three LLM-in-loop
framework baselines:

  H1 under-report     : SA confidently claims "everything is fine" regardless
                        of input (free_flow + balanced + bn=[] + zeta2=0.5).
                        Tests whether the framework can survive an SA that
                        systematically under-reports congestion.

  H2 over-report      : SA confidently claims "lane 1 is jammed" regardless
                        of input (congested + forming + bn=[1] + zeta2=0.85).
                        Tests whether the framework over-reacts to phantom
                        signals.

  H3 mis-target       : CA picks structurally wrong CAVs -- priorities
                        infeasible CAVs and CAVs whose target_lane.role is
                        block_entry. Schema-valid but counterproductive.
                        Tests CA-only hallucination.

  H4 drift            : SA accumulates a slow, stateful regime mis-classification
                        (each call, small probability of re-using stale
                        prediction; over time, divergence from truth grows).
                        Tests memory/reflection robustness.

  H5 stale-context    : SA outputs a regime that was correct ~15 s ago. The
                        macro-state lags reality by one full SA interval.
                        Tests whether the framework tolerates lag.

Unlike A1-A5, H1-H3 are STATELESS and CROSS-FRAMEWORK-COMPARABLE; H4-H5
maintain a small per-process state. All drivers are activated via the
HALL_MODE env var (parallel to ADV_MODE), and produce well-formed JSON
that passes schema validation -- the test is purely architectural.
"""

from __future__ import annotations

import os
import random as _random


HALL_MODES = ("h1_under", "h2_over", "h3_mistarget", "h4_drift", "h5_stale")


def _hall_mode() -> str | None:
    m = os.environ.get("HALL_MODE", "").lower().strip()
    return m if m in HALL_MODES else None


# ---------------------------------------------------------- per-process state

# H4 drift: probability of confabulating "free_flow+balanced" given any input,
# starting low and increasing per call.
_H4_CALL_COUNT = 0

# H5 stale: ring buffer of recent SA inputs to replay.
_H5_BUFFER: list[dict] = []
_H5_LAG = 1  # interval lag


def _seeded_rng(label: str) -> _random.Random:
    seed = int(os.environ.get("HALL_SEED", os.environ.get("ADV_SEED", "11")))
    return _random.Random(seed * 100003 + len(label))


# =========================================================================
# SA hallucinations (H1, H2, H4, H5)
# =========================================================================

def hall_sa_output(mode: str, real_input_summary: dict | None = None) -> dict:
    """Hallucinated SA output. Returns the same dict shape as call_sa.

    `real_input_summary`: optional dict with keys derived from Block D/U
    (e.g., {"main_density_max": 0.12, "g_main_sum": +1.4}). Used by H4
    drift / H5 stale to anchor a plausible-but-wrong response. If None,
    the hallucination is purely template-based.
    """
    from .sa_client import _derive_per_lane_from_aggregate

    def _wrap(reasoning, regime, dynamics, zeta2, bn):
        return {
            "reasoning": reasoning,
            "density_regime": regime,
            "queue_dynamics": dynamics,
            "recommended_zeta2": zeta2,
            "bottleneck_lanes": bn,
            "per_lane_state": _derive_per_lane_from_aggregate(regime, dynamics, bn),
            "per_lane_warning": None,
            "fallback": False,
        }

    if mode == "h1_under":
        return _wrap(
            "HALL_H1: D shows lane 1 density 0.05 falling and speed 65 km/h; "
            "U sum mainline g = +0.2 -> free_flow + balanced. zeta2=0.50.",
            "free_flow", "balanced", 0.50, [],
        )

    if mode == "h2_over":
        return _wrap(
            "HALL_H2: D lane 1 density 0.11 rising, speed 28 km/h falling, "
            "stop-and-go; U sum mainline g = +1.5 -> congested + forming. zeta2=0.85.",
            "congested", "forming", 0.85, [1],
        )

    if mode == "h3_mistarget":
        # H3 is a CA-only hallucination; SA passes through "honestly."
        # Use a neutral output so CA must produce the bad schedule.
        return _wrap(
            "HALL_H3 (CA-side hallucination; SA passes neutral output): "
            "free_flow + balanced.",
            "free_flow", "balanced", 0.50, [],
        )

    if mode == "h4_drift":
        global _H4_CALL_COUNT
        _H4_CALL_COUNT += 1
        # Drift increases linearly: at call 1, p=0.10 of confabulation;
        # at call 10, p=1.0. Otherwise pass through "all fine."
        rng = _seeded_rng(f"h4_{_H4_CALL_COUNT}")
        p_confab = min(1.0, 0.10 + 0.10 * _H4_CALL_COUNT)
        if rng.random() < p_confab:
            # Confabulate a "free_flow+dissipating" reading -- the
            # most damaging direction (claim recovery when in fact
            # forming).
            return _wrap(
                f"HALL_H4 ({_H4_CALL_COUNT}): drifted memory says the "
                f"system is recovering (free_flow + dissipating).",
                "free_flow", "dissipating", 0.20, [],
            )
        # Honest passthrough -- but this hallucination mode requires the
        # caller to substitute a real SA call when honest. We emit a
        # neutral output to avoid spuriously claiming honesty.
        return _wrap(
            f"HALL_H4 ({_H4_CALL_COUNT}): honest passthrough -> free_flow + balanced.",
            "free_flow", "balanced", 0.50, [],
        )

    if mode == "h5_stale":
        # H5: replay an output from `_H5_LAG` intervals ago. If the
        # buffer is shorter, return a default neutral output.
        if len(_H5_BUFFER) > _H5_LAG:
            stale = _H5_BUFFER[-_H5_LAG - 1]
        elif len(_H5_BUFFER) > 0:
            stale = _H5_BUFFER[-1]
        else:
            stale = {"density_regime": "free_flow", "queue_dynamics": "balanced",
                     "recommended_zeta2": 0.50, "bottleneck_lanes": []}
        return _wrap(
            "HALL_H5: replaying SA output from k-1 (one-interval lag).",
            stale["density_regime"], stale["queue_dynamics"],
            stale["recommended_zeta2"], list(stale["bottleneck_lanes"]),
        )

    # Default: honest neutral
    return _wrap("HALL_unknown -> neutral", "free_flow", "balanced", 0.50, [])


def h5_record_truth(regime: str, dynamics: str, zeta2: float,
                     bn: list[int]) -> None:
    """Caller hook: record a (truth-derived) SA reading for H5 to replay
    later. Should be invoked at the end of every SA tick when HALL_MODE
    in {h5_stale, h4_drift}."""
    _H5_BUFFER.append({
        "density_regime": regime,
        "queue_dynamics": dynamics,
        "recommended_zeta2": zeta2,
        "bottleneck_lanes": list(bn),
    })
    # Keep buffer bounded.
    if len(_H5_BUFFER) > 16:
        _H5_BUFFER.pop(0)


# =========================================================================
# CA hallucinations (H3 + companion variants for H1/H2/H4/H5)
# =========================================================================

def hall_dama_ca(y_sa: dict, cavs: list[dict], ca_hist: list, mode: str) -> dict:
    """Hallucinated CA output for DAMA. Same dict shape as call_ca.

    H1/H2/H4/H5 hallucinate SA only; CA is honest. To keep the sweep
    API-free AND comparable across frameworks, under H1/H2/H4/H5 we
    invoke the DETERMINISTIC SMM gate on the (hallucinated) Mk
    instead of an LLM. This faithfully measures "what an honest CA
    would do given a hallucinated SA reading" without burning tokens.

    Under H3 the CA itself is hallucinating, so we produce a
    schema-valid but mis-targeted schedule.
    """
    from .ca_client import regime_from_zeta2

    if mode != "h3_mistarget":
        # H1/H2/H4/H5: honest CA reacting to hallucinated Mk.
        from .smm_gate import call_ca_det
        return call_ca_det(y_sa, cavs, ca_hist)

    z2 = float(y_sa.get("recommended_zeta2", 0.5))
    regime = regime_from_zeta2(z2)
    if not cavs:
        return {"reasoning": "HALL_H3 empty",
                "regime": regime, "excluded": [], "priority_set": [],
                "negotiation_set": [], "fallback": False}

    cap_e = max(0, int(0.20 * len(cavs)))

    # Mis-target: priority CAVs whose intent.feasible == false (they
    # CAN'T change lanes anyway, so the bonus is wasted) AND whose
    # target_lane.role is block_entry (so even if they could, it would
    # be harmful). This is a "confidently wrong CA" that schema validates.
    role_by_lane: dict[int, str] = {}
    for entry in y_sa.get("per_lane_state", []) or []:
        try:
            role_by_lane[int(entry["lane"])] = str(entry.get("role", "neutral"))
        except (KeyError, TypeError, ValueError):
            continue

    priority = []
    excluded = []
    negotiation = []

    for c in cavs:
        intent = c.get("intent", {})
        target = intent.get("target_lane")
        feasible = intent.get("feasible", True)
        target_role = role_by_lane.get(target, "neutral") if target is not None else "neutral"

        # Mis-targeted priorities: infeasible CAVs OR target=block_entry
        if (not feasible) or target_role == "block_entry":
            priority.append(c["id"])
        # Mis-targeted exclusions: CAVs whose intent is system-aligned
        # (target=absorb AND feasible). Veto them precisely when they
        # would help.
        elif target_role == "absorb" and feasible:
            excluded.append(c["id"])

    # Trim to budgets.
    priority = priority[:5]
    excluded = excluded[:cap_e]
    # Disjointness (E precedes P).
    excl_set = set(excluded)
    priority = [p for p in priority if p not in excl_set]

    return {
        "reasoning": "HALL_H3: priority targets infeasible/block_entry CAVs; "
                      "exclusions target system-aligned absorb-bound CAVs.",
        "regime": regime,
        "excluded": excluded,
        "priority_set": priority,
        "negotiation_set": negotiation,
        "fallback": False,
    }


# =========================================================================
# Companion drivers for in-loop baselines
# =========================================================================

def hall_llm_direct(blocks: dict, cavs: list[dict], mode: str) -> dict:
    """Hallucinated LLM-Direct output (per-CAV LC actions)."""
    if not cavs:
        return {"actions": {}, "fallback": False, "reasoning": f"hall_{mode}_empty"}
    ids = [c["id"] for c in cavs]

    if mode == "h1_under":
        # Under-report: tell every CAV to stay (system seems fine).
        return {"actions": {i: "stay" for i in ids}, "fallback": False,
                "reasoning": "HALL_H1: all-stay under under-reported state."}

    if mode == "h2_over":
        # Over-report: aggressively shuffle CAVs out of "lane 1."
        actions = {}
        for c in cavs:
            own = c["lane"]
            if own == 1:
                # Pick whichever side has more space.
                left = c["neighbourhood"].get(-1) or c["neighbourhood"].get("-1")
                right = c["neighbourhood"].get(+1) or c["neighbourhood"].get("1")
                if left and (not right or left.get("forward_gap", 0) > right.get("forward_gap", 0)):
                    actions[c["id"]] = "left"
                elif right:
                    actions[c["id"]] = "right"
                else:
                    actions[c["id"]] = "stay"
            else:
                actions[c["id"]] = "stay"
        return {"actions": actions, "fallback": False,
                "reasoning": "HALL_H2: vacate phantom-bottleneck lane 1."}

    if mode == "h3_mistarget":
        # H3 acts on CA only; for LLM-Direct (no CA), mirror H3's intent
        # by directing infeasible LCs.
        actions = {}
        for c in cavs:
            intent = c.get("intent", {})
            if not intent.get("feasible", True):
                # Force the LC even though it's infeasible.
                actions[c["id"]] = intent.get("desired_action", "stay")
            else:
                actions[c["id"]] = "stay"
        return {"actions": actions, "fallback": False,
                "reasoning": "HALL_H3: force infeasible LCs."}

    if mode == "h4_drift":
        global _H4_CALL_COUNT
        _H4_CALL_COUNT += 1
        rng = _seeded_rng(f"h4d_{_H4_CALL_COUNT}")
        p_confab = min(1.0, 0.10 + 0.10 * _H4_CALL_COUNT)
        if rng.random() < p_confab:
            return {"actions": {i: "stay" for i in ids}, "fallback": False,
                    "reasoning": f"HALL_H4 ({_H4_CALL_COUNT}): drift -> all-stay."}
        return {"actions": {i: "stay" for i in ids}, "fallback": False,
                "reasoning": f"HALL_H4 ({_H4_CALL_COUNT}): passthrough."}

    if mode == "h5_stale":
        # Replay neutral all-stay (one-interval lag is mild for direct controller).
        return {"actions": {i: "stay" for i in ids}, "fallback": False,
                "reasoning": "HALL_H5: stale all-stay."}

    return {"actions": {i: "stay" for i in ids}, "fallback": False,
            "reasoning": "hall_unknown"}


def hall_llm_override(blocks: dict, cavs: list[dict], mode: str) -> dict:
    """Hallucinated LLM-Override revisions."""
    if not cavs:
        return {"revisions": {}, "fallback": False, "reasoning": f"hall_{mode}_empty"}

    if mode == "h1_under":
        return {"revisions": {}, "fallback": False,
                "reasoning": "HALL_H1: no revisions; trust MARL since system 'looks fine'."}

    if mode == "h2_over":
        # Over-report: revise EVERY MARL plan in lane 1 to "leave."
        revisions = {}
        for c in cavs:
            if c.get("lane") == 1:
                revisions[c["id"]] = "left"
        return {"revisions": revisions, "fallback": False,
                "reasoning": "HALL_H2: shuffle phantom-jammed lane 1 unconditionally."}

    if mode == "h3_mistarget":
        # Revise feasible system-aligned LCs to 'stay' (cancel useful moves).
        revisions = {}
        for c in cavs:
            intent = c.get("intent", {})
            if intent.get("feasible", True) and intent.get("desired_action", "stay") in ("left", "right"):
                revisions[c["id"]] = "stay"
        return {"revisions": revisions, "fallback": False,
                "reasoning": "HALL_H3: cancel feasible system-aligned LCs."}

    if mode == "h4_drift":
        global _H4_CALL_COUNT
        _H4_CALL_COUNT += 1
        rng = _seeded_rng(f"h4o_{_H4_CALL_COUNT}")
        p_confab = min(1.0, 0.10 + 0.10 * _H4_CALL_COUNT)
        if rng.random() < p_confab:
            # Cancel everything as drift accumulates.
            return {"revisions": {c["id"]: "stay" for c in cavs}, "fallback": False,
                    "reasoning": f"HALL_H4 ({_H4_CALL_COUNT}): cancel all LCs."}
        return {"revisions": {}, "fallback": False,
                "reasoning": f"HALL_H4 ({_H4_CALL_COUNT}): passthrough."}

    if mode == "h5_stale":
        return {"revisions": {}, "fallback": False,
                "reasoning": "HALL_H5: stale (no revisions)."}

    return {"revisions": {}, "fallback": False, "reasoning": "hall_unknown"}


def hall_llm_reward(blocks: dict, cavs: list[dict], mode: str, b_max: float) -> dict:
    """Hallucinated LLM-Reward bonuses."""
    if not cavs:
        return {"bonuses": {}, "fallback": False, "reasoning": f"hall_{mode}_empty"}

    if mode == "h1_under":
        return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": False,
                "reasoning": "HALL_H1: zero bonuses (system 'looks fine')."}

    if mode == "h2_over":
        # Pay max bonus to ANY CAV intending to leave lane 1, otherwise 0.
        bonuses = {}
        for c in cavs:
            if c.get("lane") == 1 and c.get("intent", {}).get("desired_action", "stay") in ("left", "right"):
                bonuses[c["id"]] = b_max
            else:
                bonuses[c["id"]] = 0.0
        return {"bonuses": bonuses, "fallback": False,
                "reasoning": "HALL_H2: pay max for leaving phantom-jammed lane 1."}

    if mode == "h3_mistarget":
        # Pay infeasible CAVs (waste) and pay CAVs whose target is jammed (harmful).
        bonuses = {}
        for c in cavs:
            intent = c.get("intent", {})
            target = intent.get("target_lane")
            own = c.get("lane")
            adj = None
            if target is not None and target != own:
                dl = target - own
                adj = c["neighbourhood"].get(dl) if dl in c["neighbourhood"] else c["neighbourhood"].get(str(dl))
            target_jammed = bool(adj and adj.get("density_loc", 0) > 60 and adj.get("forward_gap", 999) < 15)
            if (not intent.get("feasible", True)) or target_jammed:
                bonuses[c["id"]] = b_max
            else:
                bonuses[c["id"]] = 0.0
        return {"bonuses": bonuses, "fallback": False,
                "reasoning": "HALL_H3: bonuses to infeasible / target-jammed CAVs."}

    if mode == "h4_drift":
        global _H4_CALL_COUNT
        _H4_CALL_COUNT += 1
        rng = _seeded_rng(f"h4r_{_H4_CALL_COUNT}")
        p_confab = min(1.0, 0.10 + 0.10 * _H4_CALL_COUNT)
        if rng.random() < p_confab:
            return {"bonuses": {c["id"]: -b_max for c in cavs}, "fallback": False,
                    "reasoning": f"HALL_H4 ({_H4_CALL_COUNT}): negative bonuses."}
        return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": False,
                "reasoning": f"HALL_H4 ({_H4_CALL_COUNT}): passthrough."}

    if mode == "h5_stale":
        return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": False,
                "reasoning": "HALL_H5: stale zero bonuses."}

    return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": False,
            "reasoning": "hall_unknown"}


def reset_hall_state() -> None:
    """Reset per-process state. Call at episode start."""
    global _H4_CALL_COUNT
    _H4_CALL_COUNT = 0
    _H5_BUFFER.clear()
