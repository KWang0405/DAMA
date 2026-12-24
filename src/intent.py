"""
Per-CAV local intent χ_i (paper v43 §3.5).

The intent record is the agent's *voice* in the coordination decision.
It is computed by Π's own algorithm and exposed as a side-output —
DAMA neither imposes nor verifies its contents. CA reads χ_i as input
and may override the agent's stated preference through (E, P, N).

For our rule-based Π = MaplePolicy, the intent record consists of
three components per the paper:

  1. own physical state          — lane, position_x, speed_kmh
  2. local context               — neighbourhood at dl ∈ {-1, 0, +1}
  3. intended action + self-assessment
        desired_action  : "stay" | "left" | "right"
        target_lane     : int
        decision_margin : float  (Π's cost gap to second-best option)
        feasible        : bool   (kinematic / gap-acceptance check)
        self_confidence : float ∈ [0, 1]  (clipped margin / scale)

self_confidence operationalises the paper's "self value" axis: a
confident CAV has a clear preference; a hesitant CAV has tied costs
or its desired action is on the feasibility boundary.

The module separates a *pure* assembler (`assemble_intent`, takes
precomputed per-lane costs) from a *SUMO driver* (`compute_intents`,
runs shadow-MAPLE against a live `SumoSession`). The pure assembler
is unit-testable without SUMO.
"""

from __future__ import annotations

from .sumo_env import (
    SumoSession, CONTROL_ZONE_END, MAINLINE_LANES,
    FREE_FLOW_SPEED_KMH, LANE_CAPACITY,
)
from .policies import _predicted_cost_if_assign, _lane_change_safe, _coordination_gain


# Margin at which self_confidence saturates to 1. Anchored so MAPLE's
# min_improvement gate (~0.8) maps to ~0.4 confidence: the CAV "weakly"
# wants the action. Margins ≥ 2.0 saturate.
SELF_CONF_MARGIN_SCALE = 2.0


def _direction_label(target_lane: int, current_lane: int) -> str:
    if target_lane == current_lane:
        return "stay"
    if target_lane < current_lane:
        return "left"
    return "right"


def assemble_intent(current_lane: int,
                    cost_by_lane: dict[int, float],
                    feasible_by_lane: dict[int, bool],
                    margin_scale: float = SELF_CONF_MARGIN_SCALE) -> dict:
    """Pure function: given a CAV's lane and per-candidate MAPLE costs,
    return the intent dict.

    `cost_by_lane`     : {lane_index → predicted MAPLE cost}.
    `feasible_by_lane` : {lane_index → True iff lane-change-safe}.
                         current_lane should map to True.
    """
    if current_lane not in cost_by_lane:
        raise ValueError(f"current lane {current_lane} missing from cost_by_lane={cost_by_lane}")
    cur_cost = cost_by_lane[current_lane]

    # Order candidates by cost ascending; preserve stable order on ties.
    sorted_lanes = sorted(cost_by_lane.items(), key=lambda x: (x[1], abs(x[0] - current_lane)))
    best_lane, best_cost = sorted_lanes[0]
    if len(sorted_lanes) > 1:
        _, second_cost = sorted_lanes[1]
    else:
        second_cost = best_cost

    if best_lane == current_lane:
        # Π wants to stay; margin = how much better staying is than the
        # second choice (a positive number → confident stay).
        desired = "stay"
        target_lane = current_lane
        decision_margin = max(0.0, second_cost - cur_cost)
        feasible = True  # staying is always feasible
    else:
        target_lane = best_lane
        desired = _direction_label(target_lane, current_lane)
        decision_margin = max(0.0, cur_cost - best_cost)
        feasible = bool(feasible_by_lane.get(target_lane, False))

    self_confidence = max(0.0, min(1.0, decision_margin / margin_scale))

    return {
        "desired_action": desired,
        "target_lane": int(target_lane),
        "decision_margin": round(decision_margin, 3),
        "feasible": feasible,
        "self_confidence": round(self_confidence, 2),
    }


# -------------------------------------------------------------- SUMO driver

def _candidate_lanes(current_lane: int) -> list[int]:
    cands = [current_lane]
    if current_lane - 1 >= 0:
        cands.append(current_lane - 1)
    if current_lane + 1 <= MAINLINE_LANES - 1:
        cands.append(current_lane + 1)
    return cands


def compute_intents(sess: SumoSession, penetration: float,
                    zeta2: float) -> list[dict]:
    """Run shadow-MAPLE (or shadow-MARL when BACKBONE=marl) on every
    active CAV in U region. Returns spatial χ + intent block.

    Both backbones expose the same intent schema:
      desired_action ∈ {stay, left, right}
      target_lane    : int
      decision_margin: float (cost gap or logit/prob gap)
      feasible       : bool (gap-acceptance check)
      self_confidence: float in [0, 1]
    """
    import os
    backbone = os.environ.get("BACKBONE", "rule").lower()
    if backbone == "marl":
        return _compute_intents_marl(sess, zeta2)

    conn = sess.conn
    zeta1 = 1.0 - zeta2
    pigou_weight = 0.09 + 0.13 * _coordination_gain(penetration)

    intents = []
    for vid in sess.list_cavs_in_u_region():
        chi = sess.cav_context(vid)
        if chi is None:
            continue
        current_lane = chi["lane"]
        cands = _candidate_lanes(current_lane)
        cost_by_lane = {}
        feasible_by_lane = {current_lane: True}
        for lane in cands:
            cost_by_lane[lane] = _predicted_cost_if_assign(
                conn, vid, lane, zeta1, zeta2, pigou_weight,
            )
            if lane != current_lane:
                feasible_by_lane[lane] = _lane_change_safe(conn, vid, lane)
        chi["intent"] = assemble_intent(current_lane, cost_by_lane, feasible_by_lane)
        intents.append(chi)
    return intents


# Cached MARL policy for intent inference (loaded once per process).
_MARL_FOR_INTENT = None


def _get_marl_for_intent():
    global _MARL_FOR_INTENT
    if _MARL_FOR_INTENT is None:
        from .marl_backbone import MarlPolicy
        # Bare MarlPolicy used purely for forward passes; no DAMA channels.
        _MARL_FOR_INTENT = MarlPolicy()
    return _MARL_FOR_INTENT


def _compute_intents_marl(sess: SumoSession, zeta2: float) -> list[dict]:
    """Distill MARL action distribution into v43 intent records.
    Auto-handles both V2 IPPO (26-D obs, single ActorCritic) and V3
    MAPPO (28-D obs, separate Actor)."""
    import numpy as np
    import torch
    from .marl_env_v2 import build_obs_v2

    pol = _get_marl_for_intent()
    cavs = sess.list_cavs_in_u_region()
    if not cavs:
        return []

    obs_list = []
    chis = []
    for vid in cavs:
        chi = sess.cav_context(vid)
        if chi is None:
            continue
        try:
            if pol.is_v3:
                from .marl_env_v3 import build_obs_v3
                # Intent computation: don't use DAMA flags (priority_dir=0,
                # in_negotiation=0). We want the raw policy preference,
                # not the post-DAMA preference, for the intent record.
                obs = build_obs_v3(sess, vid, zeta2, 0, 0)
            else:
                obs = build_obs_v2(sess, vid, zeta2)
        except Exception:
            continue
        obs_list.append(obs)
        chis.append(chi)
    if not chis:
        return []

    obs_t = torch.as_tensor(np.stack(obs_list, axis=0),
                            dtype=torch.float32, device=pol.device)
    with torch.no_grad():
        if pol.is_v3:
            logits = pol.actor(obs_t)  # no mask: we want raw preferences
        else:
            logits, _ = pol.policy(obs_t)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    # Action mapping: 0=stay, 1=left (cur+1 in MarlEnv), 2=right (cur-1).
    # NB. marl_env.step uses action 1 → cur_lane+1 (left in our coords means higher lane index)
    #     and action 2 → cur_lane-1 (right). Phase_3 intent uses
    #     "left" for lower index and "right" for higher index — opposite!
    # Re-check: lookup in marl_env step code:
    #   action 1 and cur_lane + 1 <= MAINLINE_LANES - 1 → target = cur_lane + 1
    #   action 2 and cur_lane - 1 >= 0                  → target = cur_lane - 1
    # So action 1 = lane+1 ("right" in standard road notation? but phase_3
    # intent.py uses "left" for lane-1, "right" for lane+1). For
    # consistency we map MarlEnv action 1 → "right" (lane+1), action 2 → "left" (lane-1).
    action_to_dl = {0: 0, 1: +1, 2: -1}
    action_to_label = {0: "stay", 1: "right", 2: "left"}

    out = []
    for i, chi in enumerate(chis):
        cur_lane = chi["lane"]
        a = int(probs[i].argmax())
        # Sort probs to get top1 / top2 for margin/confidence.
        sorted_probs = sorted(probs[i].tolist(), reverse=True)
        top1, top2 = sorted_probs[0], sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        decision_margin = max(0.0, top1 - top2)
        self_confidence = top1
        target_lane = cur_lane + action_to_dl[a]
        # Bound feasibility check.
        if a == 0:
            feasible = True
            target_lane = cur_lane
        elif target_lane < 0 or target_lane >= MAINLINE_LANES:
            feasible = False
            target_lane = cur_lane
        else:
            feasible = _lane_change_safe(sess.conn, chi["id"], target_lane)
        chi["intent"] = {
            "desired_action": action_to_label[a],
            "target_lane": int(target_lane),
            "decision_margin": round(decision_margin, 3),
            "feasible": bool(feasible),
            "self_confidence": round(self_confidence, 2),
        }
        out.append(chi)
    return out
