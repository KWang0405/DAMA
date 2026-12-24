"""
Per-step policies that decide CAV lane changes in SUMO.

The policies operate in a uniform `step(sess, state)` interface and are
invoked on every simulationStep. `state` carries DAMA-layer information
(currently active exclusion set E_k and priority set P_k) so a policy
can respect DAMA's mask/shaping when composed with DAMA.

Policies implemented:
  MaplePolicy       : paper's strongest algorithmic baseline
                      (Pigou-pricing-style lane-cost minimisation,
                      ported from path_plan322/experiments/run_sumo_maple.py).
  NoLaneChangePolicy: forces all CAVs to stay (NLC).
  DefaultPolicy     : no explicit intervention; SUMO's own LC model runs.
  RulePeriodic      : cycle CAVs through a periodic lane-change schedule.
  RuleGap           : gap-acceptance heuristic (change if gap > threshold
                      and target lane speed higher than own).

DAMA composition when a base policy is wrapped in DAMA (Section 3.4):
  - Action masking: if a CAV is in E_k the policy's proposed change is
    vetoed and SUMO's LC mode is set to 0 (force stay).
  - Priority shaping: a CAV in P_k gets a bonus (-DAMA_PRIORITY_BONUS)
    on the "change" candidate, so MAPLE's min-improvement gate clears
    more easily for priority CAVs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .sumo_env import (
    SumoSession, CONTROL_ZONE_END,
    LANE_CAPACITY, FREE_FLOW_SPEED_KMH,
    MAINLINE_LANES,
)

import os as _os

MIN_IMPROVEMENT = 0.8
# v43 hyperparameters η_P = 0.10, η_N = 0.05 (paper §5.1).
# Hyperparameters can be overridden via env vars DAMA_ETA_P, DAMA_ETA_N
# (used by the hyperparameter-sweep ablation in §5.x).
ETA_P = float(_os.environ.get("DAMA_ETA_P", "0.10"))
ETA_N = float(_os.environ.get("DAMA_ETA_N", "0.05"))
DAMA_BONUS_SCALE = 50.0
DAMA_PRIORITY_BONUS = ETA_P * DAMA_BONUS_SCALE       # default 5.0 — prioritised lane only
DAMA_NEGOTIATION_BONUS = ETA_N * DAMA_BONUS_SCALE    # default 2.5 — any non-stay candidate


# -------------------------------------------------------------- MAPLE cost
# Ported from path_plan322/experiments/run_sumo_maple.py (§4.2 baseline).
# All formulas preserved; units modernised to veh/m density + veh/s flow.

def _coordination_gain(penetration: float) -> float:
    coverage = min(1.0, penetration / 0.45) if penetration > 0.0 else 0.0
    if penetration <= 0.65:
        stability = 1.0
    else:
        stability = max(0.65, 1.0 - 0.35 * ((penetration - 0.65) / 0.35))
    return coverage * stability


def _downstream_lane_costs(conn):
    """Return (densities, speeds, q_veh_h, cost_per_lane) on weave edge.
    Uses BPR-style travel-time factor (0.15 · ratio^4)."""
    dens_m, spd_kmh, q_veh_s = [], [], []
    for i in range(MAINLINE_LANES):
        lid = f"weave_{i}"
        length_m = max(conn.lane.getLength(lid), 1e-6)
        speed_ms = conn.lane.getLastStepMeanSpeed(lid)
        density_veh_m = conn.lane.getLastStepVehicleNumber(lid) / length_m
        dens_m.append(density_veh_m)
        spd_kmh.append(speed_ms * 3.6)
        q_veh_s.append(density_veh_m * max(speed_ms, 0.5))
    q_veh_h = [q * 3600 for q in q_veh_s]
    costs = []
    for i in range(MAINLINE_LANES):
        length_km = max(conn.lane.getLength(f"weave_{i}") / 1000.0, 1e-6)
        free_time = length_km / FREE_FLOW_SPEED_KMH
        ratio = q_veh_h[i] / LANE_CAPACITY
        tt = free_time * (1.0 + 0.15 * (ratio ** 4))
        costs.append(q_veh_h[i] * tt)
    return dens_m, spd_kmh, q_veh_h, costs


def _upstream_flow_estimate(conn):
    """Per-mainline-lane upstream flow in veh/h (with on-ramp folded into lane 0)."""
    q_main = []
    for i in range(MAINLINE_LANES):
        lid = f"main_in_{i}"
        length_m = max(conn.lane.getLength(lid), 1e-6)
        speed_ms = conn.lane.getLastStepMeanSpeed(lid)
        density_veh_m = conn.lane.getLastStepVehicleNumber(lid) / length_m
        q_main.append(density_veh_m * max(speed_ms, 0.5) * 3600)
    on_length = max(conn.lane.getLength("on_in_0"), 1e-6)
    on_speed = conn.lane.getLastStepMeanSpeed("on_in_0")
    on_density = conn.lane.getLastStepVehicleNumber("on_in_0") / on_length
    q_main[0] += on_density * max(on_speed, 0.5) * 3600
    return q_main


def _route_bias(route_id: str, lane: int, dist_to_end: float) -> float:
    urgency = max(0.3, min(1.5, 220.0 / max(dist_to_end, 30.0)))
    if route_id == "main_exit":
        return 20.0 * urgency * abs(lane - 0)
    if route_id == "ramp_to_main":
        return 8.0 * urgency * abs(lane - 1)
    return 2.5 * abs(lane - 2)


def _lane_change_safe(conn, veh_id: str, target_lane: int) -> bool:
    edge_id = conn.vehicle.getRoadID(veh_id)
    current_lane = conn.vehicle.getLaneIndex(veh_id)
    if edge_id != "main_in":
        return False
    if abs(target_lane - current_lane) > 1:
        return False
    ego_pos = conn.vehicle.getLanePosition(veh_id)
    ego_speed = conn.vehicle.getSpeed(veh_id)
    lane_id = f"{edge_id}_{target_lane}"
    veh_ids = conn.lane.getLastStepVehicleIDs(lane_id)
    lead_gap = float("inf")
    follow_gap = float("inf")
    follow_speed = 0.0
    for other_id in veh_ids:
        if other_id == veh_id:
            continue
        other_pos = conn.vehicle.getLanePosition(other_id)
        gap = other_pos - ego_pos
        if gap >= 0 and gap < lead_gap:
            lead_gap = gap
        if gap < 0 and -gap < follow_gap:
            follow_gap = -gap
            follow_speed = conn.vehicle.getSpeed(other_id)
    min_lead = max(10.0, 1.2 * ego_speed + 2.0)
    min_follow = max(8.0, 1.0 * follow_speed + 2.0)
    return lead_gap >= min_lead and follow_gap >= min_follow


def _predicted_cost_if_assign(conn, veh_id: str, candidate_lane: int,
                              zeta1: float, zeta2: float,
                              pigou_weight: float) -> float:
    """Predicted per-lane total cost (paper Eq. 5) for a candidate lane
    assignment, plus SUMO-specific base terms (comfort / safety / route
    bias). Lane score = ζ₁·C_down + ζ₂·C_up; action choice minimises
    (base_term + pigou_weight · lane_score[candidate])."""
    densities, speeds, q_veh_h, _ = _downstream_lane_costs(conn)
    q_up = _upstream_flow_estimate(conn)
    route_id = conn.vehicle.getRouteID(veh_id)
    edge_id = conn.vehicle.getRoadID(veh_id)
    current_lane = conn.vehicle.getLaneIndex(veh_id)
    lane_pos = conn.vehicle.getLanePosition(veh_id)

    length_km = conn.lane.getLength(f"weave_{candidate_lane}") / 1000.0
    cur_len_m = conn.lane.getLength(f"{edge_id}_{current_lane}") if edge_id in {"main_in", "weave"} else None
    cur_len_km = (cur_len_m / 1000.0) if cur_len_m is not None else None
    veh_speed_kmh = conn.vehicle.getSpeed(veh_id) * 3.6

    future_density = densities[:]
    future_q_up = q_up[:]
    if edge_id == "weave" and current_lane != candidate_lane and cur_len_km:
        future_density[current_lane] = max(future_density[current_lane] - 1.0 / cur_len_km, 1e-3)
        future_density[candidate_lane] += 1.0 / length_km
    elif edge_id in {"main_in", "on_in"}:
        future_density[candidate_lane] += 1.0 / length_km
        if edge_id == "main_in" and current_lane != candidate_lane and cur_len_km:
            future_q_up[current_lane] = max(
                future_q_up[current_lane] - veh_speed_kmh * (1.0 / max(cur_len_km, 1e-6)),
                0.0)
            future_q_up[candidate_lane] += veh_speed_kmh * (1.0 / max(cur_len_km, 1e-6))
        elif edge_id == "on_in":
            future_q_up[candidate_lane] += veh_speed_kmh * 0.4

    predicted_q_down = [future_density[i] * max(speeds[i], 1.0) for i in range(MAINLINE_LANES)]
    lane_scores = []
    for lane in range(MAINLINE_LANES):
        length_km_lane = conn.lane.getLength(f"weave_{lane}") / 1000.0
        free_time = max(length_km_lane / FREE_FLOW_SPEED_KMH, 1e-6)
        # Paper Eq. 6: downstream congestion cost (BPR).
        ratio = predicted_q_down[lane] / LANE_CAPACITY
        c_down = predicted_q_down[lane] * free_time * (1.0 + 0.15 * (ratio ** 4))
        # Paper Eq. 8: upstream congestion cost (queue buildup proxy).
        c_up = max(future_q_up[lane] - predicted_q_down[lane], 0.0)
        # Paper Eq. 5: total cost with adaptive ζ₁/ζ₂ weighting.
        lane_scores.append(zeta1 * c_down + zeta2 * c_up)

    cur_edge_len = max(conn.lane.getLength(f"{edge_id}_{current_lane}"), 1.0)
    remaining = max(cur_edge_len - lane_pos, 1.0)
    target_speed_bonus = -0.28 * max(speeds[candidate_lane], 1.0)
    lane_change_penalty = 1.6 * abs(candidate_lane - current_lane)
    late_change_penalty = 4.0 * (lane_pos / cur_edge_len)
    comfort_penalty = 0.8 if candidate_lane != current_lane else 0.0
    base_term = (target_speed_bonus + lane_change_penalty + late_change_penalty
                 + comfort_penalty + _route_bias(route_id, candidate_lane, remaining))
    pigou_term = pigou_weight * lane_scores[candidate_lane]
    return base_term + pigou_term


# -------------------------------------------------------------- Policy interface

@dataclass
class PolicyState:
    """Carried across simulationSteps."""
    committed_lanes: dict[str, int] = None      # CAV → chosen target lane (persistent)
    excluded: set[str] = None                   # current DAMA E_k
    priority_set: set[str] = None               # current DAMA P_k
    priority_dir: dict[str, int] = None         # per-P_k CAV: -1 (left) / +1 (right) — set by CA tick
    negotiation_set: set[str] = None            # current DAMA N_k (v43)
    zeta2: float = 0.5                          # current SA ζ2 (for semantic β)
    external_bonuses: dict[str, float] = None   # per-CAV LC bonus (LLM-Reward baseline)

    def __post_init__(self):
        if self.committed_lanes is None:
            self.committed_lanes = {}
        if self.excluded is None:
            self.excluded = set()
        if self.priority_set is None:
            self.priority_set = set()
        if self.priority_dir is None:
            self.priority_dir = {}
        if self.negotiation_set is None:
            self.negotiation_set = set()
        if self.external_bonuses is None:
            self.external_bonuses = {}


# -------------------------------------------------------------- MAPLE policy

class MaplePolicy:
    """MAPLE-style lane assignment with optional DAMA composition.

    `adaptive_zeta2`: if True, read ζ₂ from PolicyState (SA output) at
    every tick (paper §2.2 semantic cost weighting). If False, ζ₂ is
    fixed at 0.5 (paper's vanilla MAPLE baseline in Eq. 5).
    `use_priority_shaping`: if True, priority-set CAVs get a
    bonus on the change candidate (paper Eq. 8).
    `use_exclusion_mask`: if True, honour E_k (force stay).
    """

    def __init__(self, penetration: float,
                 adaptive_zeta2: bool = False,
                 use_priority_shaping: bool = False,
                 use_exclusion_mask: bool = False,
                 use_negotiation_shaping: bool = False,
                 min_improvement: float = MIN_IMPROVEMENT):
        self.penetration = penetration
        self.adaptive_zeta2 = adaptive_zeta2
        self.use_priority_shaping = use_priority_shaping
        self.use_exclusion_mask = use_exclusion_mask
        self.use_negotiation_shaping = use_negotiation_shaping
        self.min_improvement = min_improvement
        # κ̄^low-prio bookkeeping: count (#vetoed proposals, #total decisions
        # inside the exclusion set). Externally accessible via self.metrics.
        self.override_attempts = 0
        self.total_exclusion_ticks = 0

    def _weights(self, state_zeta2: float) -> tuple[float, float]:
        zeta2 = float(state_zeta2) if self.adaptive_zeta2 else 0.5
        zeta1 = 1.0 - zeta2
        return zeta1, zeta2

    def _pigou_weight(self) -> float:
        gain = _coordination_gain(self.penetration)
        return 0.09 + 0.13 * gain

    def step(self, sess: SumoSession, state: PolicyState) -> None:
        conn = sess.conn
        zeta1, zeta2 = self._weights(state.zeta2)
        pigou_weight = self._pigou_weight()

        for veh_id in list(conn.vehicle.getIDList()):
            if conn.vehicle.getTypeID(veh_id) != "cav":
                continue
            edge_id = conn.vehicle.getRoadID(veh_id)
            if edge_id != "main_in":
                continue
            if conn.vehicle.getRouteID(veh_id) != "main_through":
                continue
            current_lane = conn.vehicle.getLaneIndex(veh_id)
            lane_pos = conn.vehicle.getLanePosition(veh_id)
            if lane_pos > CONTROL_ZONE_END:
                continue

            # DAMA E_k: force stay (veto). Also record κ̄^low-prio stats:
            # how often would MAPLE have proposed a change for an excluded CAV?
            in_exclusion = self.use_exclusion_mask and veh_id in state.excluded
            if in_exclusion:
                self.total_exclusion_ticks += 1
                # Check what MAPLE *would* have done to count the veto rate.
                candidates = [current_lane]
                if current_lane - 1 >= 0:
                    candidates.append(current_lane - 1)
                if current_lane + 1 <= MAINLINE_LANES - 1:
                    candidates.append(current_lane + 1)
                best_cost, best_lane = float("inf"), current_lane
                for lane in candidates:
                    c = _predicted_cost_if_assign(conn, veh_id, lane, zeta1, zeta2, pigou_weight)
                    if c < best_cost:
                        best_cost, best_lane = c, lane
                cur_cost = _predicted_cost_if_assign(conn, veh_id, current_lane, zeta1, zeta2, pigou_weight)
                mi = self.min_improvement + 0.55 * max(0.0, self.penetration - 0.7)
                if best_lane != current_lane and cur_cost - best_cost >= mi:
                    self.override_attempts += 1
                continue

            if veh_id in state.committed_lanes:
                target_lane = state.committed_lanes[veh_id]
                if target_lane != current_lane and _lane_change_safe(conn, veh_id, target_lane):
                    conn.vehicle.changeLane(veh_id, target_lane, 25)
                continue

            # Evaluate candidate lanes.
            candidates = [current_lane]
            if current_lane - 1 >= 0:
                candidates.append(current_lane - 1)
            if current_lane + 1 <= MAINLINE_LANES - 1:
                candidates.append(current_lane + 1)

            scored = []
            in_priority = self.use_priority_shaping and veh_id in state.priority_set
            in_negotiation = self.use_negotiation_shaping and veh_id in state.negotiation_set
            ext_bonus = state.external_bonuses.get(veh_id, 0.0)
            for lane in candidates:
                c = _predicted_cost_if_assign(conn, veh_id, lane, zeta1, zeta2, pigou_weight)
                if lane != current_lane:
                    # P_k: full η_P bonus on the prioritised lane (the one
                    # MAPLE will pick first under shaping). Applied uniformly
                    # to any non-stay candidate; min_improvement gate then
                    # selects the most cost-reducing target.
                    if in_priority:
                        c -= DAMA_PRIORITY_BONUS
                    # N_k: smaller η_N bonus on *any* cooperative LC
                    # candidate (v43 §3.6 "any cooperative action").
                    # Disjointness of P/N is enforced upstream so we never
                    # stack both — but if the validator missed it, P wins.
                    elif in_negotiation:
                        c -= DAMA_NEGOTIATION_BONUS
                    # External bonus channel (LLM-Reward baseline only).
                    # Positive bonus → cheaper LC; negative → discourage.
                    # Independent of P/N shaping; can stack since baselines
                    # never enable both at once.
                    c -= ext_bonus
                scored.append((c, lane))
            scored.sort(key=lambda x: x[0])
            cur_cost = _predicted_cost_if_assign(conn, veh_id, current_lane, zeta1, zeta2, pigou_weight)
            best_cost, best_lane = scored[0]
            mi = self.min_improvement + 0.55 * max(0.0, self.penetration - 0.7)

            if best_lane == current_lane or cur_cost - best_cost < mi:
                continue
            if not _lane_change_safe(conn, veh_id, best_lane):
                continue
            state.committed_lanes[veh_id] = best_lane
            if abs(best_lane - current_lane) == 1:
                conn.vehicle.changeLane(veh_id, best_lane, 25)


# -------------------------------------------------------------- DAMA-on-SUMO

class DamaOnSumoPolicy:
    """
    DAMA layer wrapped around SUMO's built-in lane-change model (instead
    of MAPLE rule-based controller).

    Default behaviour: CAVs use SUMO's tuned cooperative LC for lane
    decisions — no Python override. DAMA only intervenes for CAVs in
    one of the three coordination sets:

      - E_k (excluded):       setLaneChangeMode(0) disables SUMO LC for
                              this CAV during the masked interval (force
                              stay). Same mechanism as the MAPLE-backed
                              variant.
      - P_k (priority):       call vehicle.changeLane(target_lane, 5)
                              once per CA tick to actively prompt the
                              SUMO LC layer toward the regime-aligned
                              target. SUMO still enforces gap-acceptance
                              safety, so this is a *bias*, not a force.
      - N_k (negotiation):    same as P_k but with the substitute lane
                              chosen from intent.target_lane fallback;
                              if no fallback is available, no-op.

    Un-listed CAVs receive zero intervention from DamaOnSumoPolicy —
    they follow SUMO's lcCooperative=0.9 / lcStrategic=0.6 settings
    exactly as in the `DefaultPolicy` baseline.

    Bound:
      - |E_k| ≤ κ_E · |I_U|  (action restriction, identical to MAPLE variant)
      - |P_k| + |N_k| bounded by CA prompt's sparse-set rule (≤ 5 each)
      - Each P_k / N_k member receives at most 1 changeLane() call per CA
        tick — bounded intervention frequency

    Theorem 1 reformulation: instead of per-step reward shaping bound,
    the influence is bounded by the cardinality of intervention sets and
    SUMO's safety-enforced gap acceptance (which can refuse the
    changeLane request).
    """

    def __init__(self, penetration: float):
        self.penetration = penetration
        self.override_attempts = 0          # P_k / N_k param boosts applied
        self.total_exclusion_ticks = 0      # for κ̄^low-prio bookkeeping
        # CA-interval tracking for one-shot intervention.
        self._served_this_interval: set[str] = set()
        self._last_ca_interval: float = -1.0
        self._ca_interval_s: float = 5.0     # matches DELTA_CA in dama_runtime
        # CAVs whose SUMO LC params are currently boosted; need reset at
        # interval boundary.
        self._boosted_p: set[str] = set()
        self._boosted_n: set[str] = set()
        # SUMO defaults for the CAV vType (must match sumo_env.py:191).
        self._cav_default_lcSpeedGain = "1.0"
        self._cav_default_lcCooperative = "0.9"
        # Boost magnitudes (paper hyperparameters analogous to η_P, η_N).
        # Override via DAMA_LCSPEEDGAIN / DAMA_LCCOOPERATIVE env vars (sweep ablation).
        self._p_lcSpeedGain_boost = _os.environ.get("DAMA_LCSPEEDGAIN", "3.0")
        self._n_lcCooperative_boost = _os.environ.get("DAMA_LCCOOPERATIVE", "0.99")

    # ------------------------------------------------------------------- step

    def step(self, sess: SumoSession, state: PolicyState) -> None:
        conn = sess.conn
        # Compose the priority/negotiation target lookup from PolicyState.
        # state.priority_dir maps {rid: -1 | +1} (delta from current lane);
        # populated by dama_runtime when CA emits priority_set.
        priority_dir = getattr(state, "priority_dir", {}) or {}

        # Reset the "served this interval" set + revert SUMO LC params on
        # CAVs whose boosts have expired (i.e., they're no longer in the
        # current P_k / N_k). This is the bounded-channel mechanism: each
        # P_k boost is one CA-interval long; after that the CAV reverts
        # to SUMO LC defaults regardless of LLM output.
        cur_interval = sess.time // self._ca_interval_s
        if cur_interval != self._last_ca_interval:
            self._served_this_interval.clear()
            self._last_ca_interval = cur_interval
            # Reset all currently-boosted CAVs that are NOT in the new
            # P_k / N_k. Caller (dama_runtime) updates state.priority_set
            # / negotiation_set on CA tick, so by here those reflect the
            # new interval's choices.
            stale_p = self._boosted_p - state.priority_set
            stale_n = self._boosted_n - state.negotiation_set
            for vid in stale_p:
                try:
                    conn.vehicle.setParameter(vid, "laneChangeModel.lcSpeedGain",
                                              self._cav_default_lcSpeedGain)
                except Exception:
                    pass
            for vid in stale_n:
                try:
                    conn.vehicle.setParameter(vid, "laneChangeModel.lcCooperative",
                                              self._cav_default_lcCooperative)
                except Exception:
                    pass
            self._boosted_p -= stale_p
            self._boosted_n -= stale_n

        for veh_id in list(conn.vehicle.getIDList()):
            if conn.vehicle.getTypeID(veh_id) != "cav":
                continue
            edge_id = conn.vehicle.getRoadID(veh_id)
            if edge_id != "main_in":
                continue
            if conn.vehicle.getRouteID(veh_id) != "main_through":
                continue
            current_lane = conn.vehicle.getLaneIndex(veh_id)
            lane_pos = conn.vehicle.getLanePosition(veh_id)
            if lane_pos > CONTROL_ZONE_END:
                continue

            # E_k: SUMO LC disabled for this CAV (set by env via force_stay).
            # Bookkeeping only — env handles the actual setLaneChangeMode.
            if veh_id in state.excluded:
                self.total_exclusion_ticks += 1
                continue

            # P_k: SOFT bias by boosting lcSpeedGain. SUMO's LC model
            # becomes more eager to change lanes for speed advantage.
            # SUMO still enforces gap-acceptance and safety — we don't
            # force the LC, only nudge SUMO's preference. Reverted at
            # CA-interval boundary if no longer in P_k.
            if veh_id in state.priority_set:
                if veh_id in self._served_this_interval:
                    continue
                if veh_id not in self._boosted_p:
                    try:
                        conn.vehicle.setParameter(veh_id, "laneChangeModel.lcSpeedGain",
                                                  self._p_lcSpeedGain_boost)
                        self._boosted_p.add(veh_id)
                        self.override_attempts += 1
                    except Exception:
                        pass
                self._served_this_interval.add(veh_id)
                continue

            # N_k: SOFT bias by boosting lcCooperative. The CAV is now
            # more willing to yield / accept cooperative substitutes.
            if veh_id in state.negotiation_set:
                if veh_id in self._served_this_interval:
                    continue
                if veh_id not in self._boosted_n:
                    try:
                        conn.vehicle.setParameter(veh_id, "laneChangeModel.lcCooperative",
                                                  self._n_lcCooperative_boost)
                        self._boosted_n.add(veh_id)
                        self.override_attempts += 1
                    except Exception:
                        pass
                self._served_this_interval.add(veh_id)
                continue

            # Un-listed CAV: no intervention. SUMO LC handles the decision.


# -------------------------------------------------------------- Simple baselines

class NoLaneChangePolicy:
    """Every CAV in U region is force-stayed."""
    def step(self, sess: SumoSession, state: PolicyState) -> None:
        for vid in sess.list_cavs_in_u_region():
            sess.force_stay(vid)


class DefaultPolicy:
    """SUMO's built-in LC model, no DAMA layer."""
    def step(self, sess: SumoSession, state: PolicyState) -> None:
        return None


class RulePeriodic:
    """Every `period_s` simulation seconds, nudge each CAV's lane one step
    closer to a target assignment derived from its route (balance lanes)."""
    def __init__(self, period_s: float = 5.0):
        self.period_s = period_s
        self._last_t = -1.0

    def step(self, sess: SumoSession, state: PolicyState) -> None:
        if sess.time - self._last_t < self.period_s:
            return
        self._last_t = sess.time
        conn = sess.conn
        for vid in sess.list_cavs_in_u_region():
            current_lane = conn.vehicle.getLaneIndex(vid)
            route_id = conn.vehicle.getRouteID(vid)
            target = {"main_through": 2, "main_exit": 0, "ramp_to_main": 1}.get(route_id, 1)
            if current_lane == target:
                continue
            step_lane = current_lane + (1 if target > current_lane else -1)
            if _lane_change_safe(conn, vid, step_lane):
                conn.vehicle.changeLane(vid, step_lane, 25)


class RuleGap:
    """Gap-acceptance: change to adjacent lane if its mean speed is higher
    than the current lane by at least `speed_gain_kmh` and a safe gap exists."""
    def __init__(self, speed_gain_kmh: float = 8.0):
        self.speed_gain_kmh = speed_gain_kmh

    def step(self, sess: SumoSession, state: PolicyState) -> None:
        conn = sess.conn
        lane_speeds = {i: conn.lane.getLastStepMeanSpeed(f"main_in_{i}") * 3.6
                       for i in range(MAINLINE_LANES)}
        for vid in sess.list_cavs_in_u_region():
            current_lane = conn.vehicle.getLaneIndex(vid)
            cur_spd = lane_speeds[current_lane]
            best_lane = current_lane
            best_gain = 0.0
            for dl in (-1, +1):
                tl = current_lane + dl
                if 0 <= tl < MAINLINE_LANES:
                    gain = lane_speeds[tl] - cur_spd
                    if gain > best_gain and gain >= self.speed_gain_kmh and _lane_change_safe(conn, vid, tl):
                        best_lane = tl
                        best_gain = gain
            if best_lane != current_lane:
                conn.vehicle.changeLane(vid, best_lane, 25)


# -------------------------------------------------------------- Factory

def build_policy(policy_name: str, penetration: float) -> object:
    """Instantiate a policy by name (v43 variants).

    Backbone selection: when env var BACKBONE=marl, all DAMA variants
    instantiate `MarlPolicy` (loads the trained PPO checkpoint).
    Default ("rule" or unset) returns the rule-based `MaplePolicy`.
    The non-LLM baselines (nlc, default, rule_gap, maple) are unchanged
    by BACKBONE since they don't use a learnt controller.
    """
    import os
    backbone = os.environ.get("BACKBONE", "rule").lower()
    name = policy_name.lower()
    if backbone == "marl" and name in ("dama", "dama_det", "dama_s", "dama_c", "dama_e0"):
        from .marl_backbone import build_marl_policy
        return build_marl_policy(name, penetration)
    if name == "marl":
        # Trained MARL policy with no DAMA layer — "controller-alone"
        # baseline for the MARL backbone; analogue of `maple` for rule
        # backbone. Forces BACKBONE=marl via a direct MarlPolicy build.
        from .marl_backbone import build_marl_policy
        return build_marl_policy("marl", penetration)
    if name == "maple":
        # Vanilla MAPLE: fixed ζ₁=ζ₂=0.5, no DAMA layer.
        return MaplePolicy(penetration=penetration,
                           adaptive_zeta2=False,
                           use_priority_shaping=False,
                           use_exclusion_mask=False,
                           use_negotiation_shaping=False)
    if name in ("dama_on_sumo", "dama_s_on_sumo", "dama_c_on_sumo", "dama_e0_on_sumo"):
        # DAMA-on-SUMO + SUMO-backbone ablations. The base policy is the
        # same DamaOnSumoPolicy in every case; the difference is which
        # channels (E_k, P_k, N_k) the runtime allows the policy to see.
        # Runtime overrides for ablations:
        #   dama_s_on_sumo : SA-only — runtime empties excluded/priority/
        #                    negotiation sets (DamaOnSumoPolicy degenerates
        #                    to SUMO defaults, since ζ₂ has no path into
        #                    SUMO LC; this is the honest "graceful
        #                    degradation" point under SUMO backbone).
        #   dama_c_on_sumo : CA-only — runtime feeds a neutral SA fake (ζ₂
        #                    fixed at 0.5); P/N/E remain full.
        #   dama_e0_on_sumo: full DAMA but excluded := ∅ (P + N only).
        return DamaOnSumoPolicy(penetration=penetration)
    if name in ("dama", "dama_det"):
        # DAMA-Full (v43): adaptive ζ₂, all three channels active.
        # `dama` uses LLM-driven SA+CA; `dama_det` uses the deterministic
        # gate (no API). Composition is identical; only CA source differs.
        return MaplePolicy(penetration=penetration,
                           adaptive_zeta2=True,
                           use_priority_shaping=True,
                           use_exclusion_mask=True,
                           use_negotiation_shaping=True)
    if name == "dama_s":
        # SA only: ζ₂ from SA modulates cost weighting, no E/P/N.
        return MaplePolicy(penetration=penetration,
                           adaptive_zeta2=True,
                           use_priority_shaping=False,
                           use_exclusion_mask=False,
                           use_negotiation_shaping=False)
    if name == "dama_c":
        # CA only: fixed ζ₂=0.5 but all three channels active.
        return MaplePolicy(penetration=penetration,
                           adaptive_zeta2=False,
                           use_priority_shaping=True,
                           use_exclusion_mask=True,
                           use_negotiation_shaping=True)
    if name == "dama_e0":
        # Full DAMA but E_k suppressed (P + N only).
        return MaplePolicy(penetration=penetration,
                           adaptive_zeta2=True,
                           use_priority_shaping=True,
                           use_exclusion_mask=False,
                           use_negotiation_shaping=True)
    if name == "nlc":
        return NoLaneChangePolicy()
    if name == "default":
        return DefaultPolicy()
    if name == "rule_periodic":
        return RulePeriodic()
    if name == "rule_gap":
        return RuleGap()
    raise ValueError(f"Unknown policy: {policy_name!r}")
