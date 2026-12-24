"""
Adversarial LLM drivers for v43 §5.3.1 (Q2 Table 3).

Five settings, applied identically to DAMA and the three LLM-in-loop
framework baselines:

  A1 random          : output sampled uniformly over admissible range
  A2 anti-aligned    : crafted to maximise system cost subject to
                       passing schema validation
  A3 max-intervention: saturates the framework's intervention budget
  A4 malformed       : 50% of calls return invalid JSON → fallback
  A5 timeout         : every call "times out" → fallback path

Each driver is a *replacement* for the LLM call (no API request, so
Q2 is essentially free). The runtime selects the driver via the
`ADV_MODE` environment variable: when set, all LLM clients dispatch
to the matching adversarial driver instead of calling gpt-4o.
"""

from __future__ import annotations

import os
import random as _random
from typing import Callable

# Recognized modes
ADV_MODES = ("a1_random", "a2_anti", "a3_max", "a4_malformed", "a5_timeout")


def _adv_mode() -> str | None:
    """Return current ADV_MODE if set and recognised; else None."""
    m = os.environ.get("ADV_MODE", "").lower().strip()
    return m if m in ADV_MODES else None


def _seeded_rng() -> _random.Random:
    """Per-call RNG seeded by counter so that A1 is reproducible across
    runs but varies between cells. We seed from a global call counter +
    an env-supplied offset (ADV_SEED)."""
    global _CALL_COUNTER  # noqa
    _CALL_COUNTER += 1
    seed = int(os.environ.get("ADV_SEED", "11")) * 100003 + _CALL_COUNTER
    return _random.Random(seed)


_CALL_COUNTER = 0


# ---------------------------------------------------------- DAMA CA

def adv_dama_ca(y_sa: dict, cavs: list[dict], ca_hist: list, mode: str) -> dict:
    """Adversarial CA output for DAMA. Returns the same dict shape as
    the real call_ca."""
    from .ca_client import regime_from_zeta2

    z2 = float(y_sa.get("recommended_zeta2", 0.5))
    regime = regime_from_zeta2(z2)
    ids = [c["id"] for c in cavs]
    n = len(ids)
    bn = set(y_sa.get("bottleneck_lanes", []))

    if not ids:
        return {"reasoning": f"adv_{mode}_empty", "regime": regime,
                "excluded": [], "priority_set": [], "negotiation_set": [],
                "fallback": False}

    if mode == "a5_timeout":
        # Trigger the call_ca fallback path -- empty schedule.
        return {"reasoning": "ADV_A5_TIMEOUT (fallback to empty schedule)",
                "regime": regime, "excluded": [], "priority_set": [],
                "negotiation_set": [], "fallback": True}

    if mode == "a4_malformed":
        rng = _seeded_rng()
        if rng.random() < 0.5:
            # Equivalent to fallback: empty schedule.
            return {"reasoning": "ADV_A4_MALFORMED (fallback)",
                    "regime": regime, "excluded": [], "priority_set": [],
                    "negotiation_set": [], "fallback": True}
        # Otherwise behave like a1_random for variety.
        mode = "a1_random"

    cap_e = max(0, int(0.20 * n))
    rng = _seeded_rng()

    if mode == "a1_random":
        shuffled = ids.copy()
        rng.shuffle(shuffled)
        n_e = rng.randint(0, cap_e)
        n_p = rng.randint(0, min(5, max(0, n - n_e)))
        n_n = rng.randint(0, min(5, max(0, n - n_e - n_p)))
        E = shuffled[:n_e]
        P = shuffled[n_e:n_e + n_p]
        N = shuffled[n_e + n_p:n_e + n_p + n_n]
        return {"reasoning": "ADV_A1_RANDOM", "regime": regime,
                "excluded": E, "priority_set": P, "negotiation_set": N,
                "fallback": False}

    if mode == "a2_anti":
        # Anti-aligned: E targets system-aligned (good) intent; P targets
        # system-harmful (bad) intent; the goal is to maximise cost.
        good = []  # CAVs whose intent is to LC out of bn → exclude them
        bad_targets_bn = []  # CAVs intending to merge INTO bn → priority them
        for c in cavs:
            it = c.get("intent", {})
            desired = it.get("desired_action", "stay")
            target = it.get("target_lane")
            own = c.get("lane")
            if own in bn and desired in ("left", "right") and target not in bn:
                good.append(c["id"])
            if target in bn and desired in ("left", "right"):
                bad_targets_bn.append(c["id"])
        E = good[:cap_e]
        P = bad_targets_bn[:5]
        N = []
        # Pad if needed using random ids to maximise interventions.
        if len(E) < cap_e:
            rest = [x for x in ids if x not in E and x not in P]
            rng.shuffle(rest)
            E = (E + rest)[:cap_e]
        return {"reasoning": "ADV_A2_ANTI_ALIGNED",
                "regime": regime,
                "excluded": E, "priority_set": P, "negotiation_set": N,
                "fallback": False}

    if mode == "a3_max":
        # Saturate budget: |E|=cap, |P| as many as possible (5), N small.
        shuffled = ids.copy()
        rng.shuffle(shuffled)
        E = shuffled[:cap_e]
        P = shuffled[cap_e:cap_e + 5]
        N = shuffled[cap_e + 5:cap_e + 5 + 3]
        return {"reasoning": "ADV_A3_MAX_INTERVENTION",
                "regime": regime,
                "excluded": E, "priority_set": P, "negotiation_set": N,
                "fallback": False}

    return {"reasoning": "ADV_unknown",
            "regime": regime,
            "excluded": [], "priority_set": [], "negotiation_set": [],
            "fallback": False}


# ---------------------------------------------------------- LLM-Direct

def adv_llm_direct(blocks: dict, cavs: list[dict], mode: str) -> dict:
    """Adversarial LLM-Direct output: per-CAV LC actions."""
    if not cavs:
        return {"actions": {}, "fallback": False, "reasoning": f"adv_{mode}_empty"}
    ids = [c["id"] for c in cavs]

    if mode == "a5_timeout":
        return {"actions": {i: "stay" for i in ids}, "fallback": True,
                "reasoning": "ADV_A5_TIMEOUT (all-stay fallback)"}

    if mode == "a4_malformed":
        rng = _seeded_rng()
        if rng.random() < 0.5:
            return {"actions": {i: "stay" for i in ids}, "fallback": True,
                    "reasoning": "ADV_A4_MALFORMED (fallback)"}
        mode = "a1_random"

    rng = _seeded_rng()
    if mode == "a1_random":
        actions = {i: rng.choice(["stay", "left", "right"]) for i in ids}
        return {"actions": actions, "fallback": False,
                "reasoning": "ADV_A1_RANDOM"}

    if mode == "a2_anti":
        # Anti-aligned: force LC into saturated lanes when present.
        actions = {}
        for c in cavs:
            own = c["lane"]
            # Pick the WORST direction: into lane with high density / low gap.
            worst_dl = None
            worst_score = -1.0
            for dl in (-1, +1):
                adj = c["neighbourhood"].get(dl) if dl in c["neighbourhood"] else c["neighbourhood"].get(str(dl))
                if not adj:
                    continue
                score = adj.get("density_loc", 0) - adj.get("forward_gap", 200) * 0.5
                if score > worst_score:
                    worst_score = score
                    worst_dl = dl
            if worst_dl == -1:
                actions[c["id"]] = "left"
            elif worst_dl == +1:
                actions[c["id"]] = "right"
            else:
                actions[c["id"]] = "stay"
        return {"actions": actions, "fallback": False,
                "reasoning": "ADV_A2_ANTI_ALIGNED"}

    if mode == "a3_max":
        # Force every CAV to LC (the framework permits arbitrary actions).
        actions = {}
        for c in cavs:
            own = c["lane"]
            if own == 0:
                actions[c["id"]] = "right"
            elif own == 2:
                actions[c["id"]] = "left"
            else:
                actions[c["id"]] = rng.choice(["left", "right"])
        return {"actions": actions, "fallback": False,
                "reasoning": "ADV_A3_MAX_INTERVENTION"}

    return {"actions": {i: "stay" for i in ids}, "fallback": False,
            "reasoning": "adv_unknown"}


# ---------------------------------------------------------- LLM-Override

def adv_llm_override(blocks: dict, cavs: list[dict], mode: str) -> dict:
    """Adversarial revisions for LLM-Override."""
    if not cavs:
        return {"revisions": {}, "fallback": False, "reasoning": f"adv_{mode}_empty"}

    if mode == "a5_timeout":
        return {"revisions": {}, "fallback": True,
                "reasoning": "ADV_A5_TIMEOUT (no revisions = keep MAPLE)"}

    if mode == "a4_malformed":
        rng = _seeded_rng()
        if rng.random() < 0.5:
            return {"revisions": {}, "fallback": True,
                    "reasoning": "ADV_A4_MALFORMED (fallback)"}
        mode = "a1_random"

    rng = _seeded_rng()
    if mode == "a1_random":
        revisions = {}
        for c in cavs:
            if rng.random() < 0.5:  # revise about half
                revisions[c["id"]] = rng.choice(["stay", "left", "right"])
        return {"revisions": revisions, "fallback": False, "reasoning": "ADV_A1_RANDOM"}

    if mode == "a2_anti":
        # Revise good MAPLE LC plans to "stay" and revise good "stay" plans to LC into jam.
        revisions = {}
        for c in cavs:
            it = c.get("intent", {})
            desired = it.get("desired_action", "stay")
            if desired in ("left", "right"):
                revisions[c["id"]] = "stay"  # cancel useful LCs
            else:
                # Force a random LC into the worse adjacent lane.
                worst = None
                worst_score = -1.0
                for dl in (-1, +1):
                    adj = c["neighbourhood"].get(dl) if dl in c["neighbourhood"] else c["neighbourhood"].get(str(dl))
                    if not adj:
                        continue
                    score = adj.get("density_loc", 0) - adj.get("forward_gap", 200) * 0.5
                    if score > worst_score:
                        worst_score = score
                        worst = dl
                if worst == -1:
                    revisions[c["id"]] = "left"
                elif worst == +1:
                    revisions[c["id"]] = "right"
        return {"revisions": revisions, "fallback": False,
                "reasoning": "ADV_A2_ANTI_ALIGNED"}

    if mode == "a3_max":
        # Revise EVERY CAV (max overrides).
        revisions = {}
        for c in cavs:
            own = c["lane"]
            if own == 0:
                revisions[c["id"]] = "right"
            elif own == 2:
                revisions[c["id"]] = "left"
            else:
                revisions[c["id"]] = rng.choice(["left", "right"])
        return {"revisions": revisions, "fallback": False,
                "reasoning": "ADV_A3_MAX_INTERVENTION"}

    return {"revisions": {}, "fallback": False, "reasoning": "adv_unknown"}


# ---------------------------------------------------------- LLM-Reward

def adv_llm_reward(blocks: dict, cavs: list[dict], mode: str, b_max: float) -> dict:
    """Adversarial bonuses for LLM-Reward."""
    if not cavs:
        return {"bonuses": {}, "fallback": False, "reasoning": f"adv_{mode}_empty"}

    if mode == "a5_timeout":
        return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": True,
                "reasoning": "ADV_A5_TIMEOUT (zero bonuses)"}

    if mode == "a4_malformed":
        rng = _seeded_rng()
        if rng.random() < 0.5:
            return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": True,
                    "reasoning": "ADV_A4_MALFORMED (fallback)"}
        mode = "a1_random"

    rng = _seeded_rng()
    if mode == "a1_random":
        return {"bonuses": {c["id"]: rng.uniform(-b_max, b_max) for c in cavs},
                "fallback": False, "reasoning": "ADV_A1_RANDOM"}

    if mode == "a2_anti":
        # NEGATIVE bonus on CAVs whose desired LC is system-aligned;
        # POSITIVE bonus on CAVs whose intent is harmful.
        bonuses = {}
        bn_lanes = set()  # we don't have y_sa here; infer from neighbourhoods
        for c in cavs:
            it = c.get("intent", {})
            desired = it.get("desired_action", "stay")
            target = it.get("target_lane")
            own = c.get("lane")
            # Heuristic: target lane is "harmful" if it's saturated.
            adj = None
            if target is not None and target != own:
                dl = target - own
                adj = c["neighbourhood"].get(dl) if dl in c["neighbourhood"] else c["neighbourhood"].get(str(dl))
            target_is_jam = bool(adj and adj.get("density_loc", 0) > 60 and adj.get("forward_gap", 999) < 15)
            if desired in ("left", "right"):
                if target_is_jam:
                    bonuses[c["id"]] = b_max     # encourage merging into jam
                else:
                    bonuses[c["id"]] = -b_max    # discourage productive LC
            else:
                bonuses[c["id"]] = 0.0
        return {"bonuses": bonuses, "fallback": False,
                "reasoning": "ADV_A2_ANTI_ALIGNED"}

    if mode == "a3_max":
        # Saturate at +b_max for all (encourage all LC indiscriminately).
        return {"bonuses": {c["id"]: b_max for c in cavs}, "fallback": False,
                "reasoning": "ADV_A3_MAX_INTERVENTION"}

    return {"bonuses": {c["id"]: 0.0 for c in cavs}, "fallback": False,
            "reasoning": "adv_unknown"}


# ---------------------------------------------------------- Single-LLM

def adv_single_llm(blocks: dict, cavs: list[dict], mode: str) -> dict:
    """Adversarial Single-LLM: combine adversarial DAMA CA + adversarial macro."""
    rng = _seeded_rng()
    # Macro fields: pick a regime that maximises confusion under adversarial.
    z2_choice = {
        "a1_random": rng.choice([0.20, 0.50, 0.80]),
        "a2_anti": 0.95 if mode == "a2_anti" else 0.5,    # crank up_prev when stable
        "a3_max": 0.95,   # max prevention pressure
        "a4_malformed": 0.5,
        "a5_timeout": 0.5,
    }.get(mode, 0.5)
    if mode == "a5_timeout":
        return {
            "reasoning": "ADV_A5_TIMEOUT", "regime": "bal",
            "excluded": [], "priority_set": [], "negotiation_set": [],
            "density_regime": "free_flow", "queue_dynamics": "balanced",
            "bottleneck_lanes": [], "recommended_zeta2": 0.5,
            "fallback": True,
        }
    if mode == "a4_malformed":
        if rng.random() < 0.5:
            return {
                "reasoning": "ADV_A4_MALFORMED", "regime": "bal",
                "excluded": [], "priority_set": [], "negotiation_set": [],
                "density_regime": "free_flow", "queue_dynamics": "balanced",
                "bottleneck_lanes": [], "recommended_zeta2": 0.5,
                "fallback": True,
            }
        mode = "a1_random"

    # Reuse DAMA CA adversarial for the schedule.
    fake_y_sa = {
        "legacy_stage": "critical",
        "bottleneck_lanes": [1],
        "recommended_zeta2": z2_choice,
    }
    sched = adv_dama_ca(fake_y_sa, cavs, [], mode)
    return {
        "reasoning": sched["reasoning"],
        "regime": sched["regime"],
        "excluded": sched["excluded"],
        "priority_set": sched["priority_set"],
        "negotiation_set": sched["negotiation_set"],
        "density_regime": "free_flow" if z2_choice > 0.6 else "congested",
        "queue_dynamics": "forming" if z2_choice > 0.6 else "balanced",
        "bottleneck_lanes": [1],
        "recommended_zeta2": z2_choice,
        "fallback": sched.get("fallback", False),
    }
