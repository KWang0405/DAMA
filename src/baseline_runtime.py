"""
Runtime for the four LLM-in-loop baselines (v43 §5.2 Q1).

  llm_direct    : LLM emits per-CAV LC actions; executed directly,
                  no MAPLE backbone.
  llm_override  : MAPLE proposes (via intent.py shadow); LLM revises
                  individual actions; revised actions applied.
  llm_reward    : MAPLE backbone runs every step; LLM emits per-CAV
                  bonus added to MAPLE's cost via PolicyState.external_bonuses.
  single_llm    : Combined SA+CA call producing both macro + (E, P, N);
                  MAPLE backbone consumes the schedule like DAMA.

Each baseline reuses the SUMO + intent + metrics infrastructure from
dama_runtime; only the LLM call shape and how its output reaches Π
differs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .sumo_env import SumoSession, RunConfig, MAINLINE_LANES
from .policies import build_policy, PolicyState
from .intent import compute_intents
from .baseline_clients import (
    call_llm_direct, call_llm_override, call_llm_reward, call_single_llm,
    B_MAX,
)
from .dama_runtime import (
    SaOutput, CaOutput, IntervalFeedback, EpisodeLog,
    DELTA_CA, DELTA_SA,
    build_block_d, build_block_u, build_block_f,
    _mainline_state, _mainline_inflow_gaps,
    _apply_exclusions, _ctotal_weave,
)
from .ca_client import regime_from_zeta2

BASELINES = ("llm_direct", "llm_override", "llm_reward", "single_llm")


def _apply_action(sess: SumoSession, vid: str, action: str, duration: float = 5.0) -> bool:
    """Apply an LC action to a CAV. Returns True on attempted action."""
    if vid not in sess.conn.vehicle.getIDList():
        return False
    cur = sess.conn.vehicle.getLaneIndex(vid)
    if action == "stay":
        # Suppress SUMO's own LC for this step; reset next step.
        sess.conn.vehicle.setLaneChangeMode(vid, 0)
        return True
    if action == "left" and cur - 1 >= 0:
        sess.conn.vehicle.changeLane(vid, cur - 1, duration)
        return True
    if action == "right" and cur + 1 <= MAINLINE_LANES - 1:
        sess.conn.vehicle.changeLane(vid, cur + 1, duration)
        return True
    return False


def run_baseline_episode(cfg: RunConfig, cfg_path: Path, baseline: str,
                          max_warmup_for_llm: int = 15,
                          verbose: bool = False) -> EpisodeLog:
    """Run one baseline episode under the given LLM-in-loop method."""
    if baseline not in BASELINES:
        raise ValueError(f"unknown baseline: {baseline!r}; expected one of {BASELINES}")

    log = EpisodeLog(cfg=cfg)
    # Trajectory buffers
    dens_traj: list[list[float]] = []
    spd_traj: list[list[float]] = []
    sa_hist_for_block_f: list[dict] = []

    # Build base policy:
    #   llm_direct  : MAPLE NOT used; we drive SUMO ourselves.
    #   others      : MAPLE backbone, same as DAMA-Full's composition.
    pol = None
    pstate = PolicyState(zeta2=0.5)
    if baseline != "llm_direct":
        # Use full MaplePolicy so DAMA channels are wired (single_llm) and
        # external_bonuses path is wired (llm_reward).
        pol_name = "dama" if baseline == "single_llm" else "maple"
        pol = build_policy(pol_name, cfg.penetration)

    # OOD-3 incident logic (same as dama_runtime)
    incident_lane = cfg.extra.get("incident_lane") if cfg.extra else None
    incident_start = cfg.extra.get("incident_start_s") if cfg.extra else None
    incident_duration = cfg.extra.get("incident_duration_s") if cfg.extra else None
    incident_end = (incident_start + incident_duration
                    if incident_start is not None and incident_duration is not None
                    else None)
    incident_active = False
    weave_speed_limit_ms = 25.0

    # For LLM-Direct: cache last-tick decisions to apply each step.
    direct_actions: dict[str, str] = {}
    # For LLM-Override: cache last-tick final-actions (revisions + MAPLE).
    override_actions: dict[str, str] = {}
    prev_excluded: set[str] = set()

    with SumoSession(cfg, cfg_path) as sess:
        while sess.time < cfg.sim_end:
            sess.step()
            t = int(sess.time)

            # Safety metrics (post-warmup, per simulation step).
            if t >= cfg.warmup:
                try:
                    log.n_collisions += sess.conn.simulation.getCollidingVehiclesNumber()
                except Exception:
                    pass
                try:
                    veh_ids = sess.conn.vehicle.getIDList()
                    n_brk = 0
                    min_ttc = float("inf")
                    for vid in veh_ids:
                        a = sess.conn.vehicle.getAcceleration(vid)
                        if a < -3.0:
                            n_brk += 1
                        try:
                            leader = sess.conn.vehicle.getLeader(vid, 100.0)
                        except Exception:
                            leader = None
                        if leader:
                            lead_id, gap = leader
                            v_self = sess.conn.vehicle.getSpeed(vid)
                            v_lead = sess.conn.vehicle.getSpeed(lead_id)
                            dv = v_self - v_lead
                            if dv > 0.5 and gap > 0:
                                ttc = gap / dv
                                if ttc < min_ttc:
                                    min_ttc = ttc
                    log.n_emergency_brakes += n_brk
                    if min_ttc != float("inf"):
                        log.min_ttc_log.append(min_ttc)
                except Exception:
                    pass

            # Incident apply / release
            if incident_lane is not None and incident_start is not None and incident_end is not None:
                lane_id = f"weave_{incident_lane}"
                should_block = (incident_start <= t < incident_end)
                if should_block and not incident_active:
                    sess.conn.lane.setMaxSpeed(lane_id, 0.1)
                    incident_active = True
                elif not should_block and incident_active:
                    sess.conn.lane.setMaxSpeed(lane_id, weave_speed_limit_ms)
                    incident_active = False

            # Trajectories
            dens, spd, _ = _mainline_state(sess)
            dens_traj.append(dens)
            spd_traj.append(spd)
            if len(dens_traj) > 6:
                dens_traj = dens_traj[-6:]
                spd_traj = spd_traj[-6:]

            # ---------------------------------------- LLM tick (every Δt_CA)
            if t > 0 and t % DELTA_CA == 0 and t >= max_warmup_for_llm:
                _, _, std_now = _mainline_state(sess)
                g_main, g_ramp = _mainline_inflow_gaps(sess)
                blocks = {
                    "block_d": build_block_d(dens_traj, spd_traj, std_now),
                    "block_u": build_block_u(g_main, g_ramp),
                    "block_f": build_block_f(sa_hist_for_block_f),
                }
                t0 = time.time()
                if baseline == "llm_direct":
                    cavs = [c for c in (sess.cav_context(v) for v in sess.list_cavs_in_u_region()) if c is not None]
                    raw = call_llm_direct(blocks, cavs)
                    direct_actions = raw["actions"]
                    fallback = raw["fallback"]
                    # Log as a "ca call" with synthetic regime.
                    ca_out = CaOutput(
                        t=sess.time, regime="bal",
                        excluded=[], priority_set=[], negotiation_set=[],
                        reasoning=f"[llm_direct] {raw.get('reasoning', '')[:200]}",
                        fallback=fallback,
                    )
                elif baseline == "llm_override":
                    cavs = compute_intents(sess, cfg.penetration, pstate.zeta2)
                    raw = call_llm_override(blocks, cavs)
                    revisions = raw["revisions"]
                    fallback = raw["fallback"]
                    # Build final action map: revisions override MAPLE proposals.
                    override_actions = {}
                    for c in cavs:
                        cid = c["id"]
                        override_actions[cid] = revisions.get(cid, c["intent"]["desired_action"])
                    ca_out = CaOutput(
                        t=sess.time, regime="bal",
                        excluded=[], priority_set=[], negotiation_set=[],
                        reasoning=f"[llm_override] revised {len(revisions)}: {raw.get('reasoning', '')[:160]}",
                        fallback=fallback,
                    )
                elif baseline == "llm_reward":
                    cavs = compute_intents(sess, cfg.penetration, pstate.zeta2)
                    # b_max read from LLM_REWARD_BMAX env var (default B_MAX=5.0)
                    # to allow shaping-coefficient sweeps without code changes.
                    import os as _os
                    _bmax = float(_os.environ.get("LLM_REWARD_BMAX", str(B_MAX)))
                    raw = call_llm_reward(blocks, cavs, b_max=_bmax)
                    pstate.external_bonuses = dict(raw["bonuses"])
                    fallback = raw["fallback"]
                    ca_out = CaOutput(
                        t=sess.time, regime="bal",
                        excluded=[], priority_set=[], negotiation_set=[],
                        reasoning=f"[llm_reward] |b|>0: "
                                  f"{sum(1 for v in raw['bonuses'].values() if abs(v) > 0.01)}; "
                                  f"{raw.get('reasoning', '')[:150]}",
                        fallback=fallback,
                    )
                elif baseline == "single_llm":
                    cavs = compute_intents(sess, cfg.penetration, pstate.zeta2)
                    raw = call_single_llm(blocks, cavs)
                    fallback = raw["fallback"]
                    # Apply Z_k and macro-state.
                    pstate.zeta2 = raw["recommended_zeta2"]
                    pstate.excluded = set(raw["excluded"])
                    pstate.priority_set = set(raw["priority_set"])
                    pstate.negotiation_set = set(raw["negotiation_set"])
                    _apply_exclusions(sess, raw["excluded"], prev_excluded)
                    prev_excluded = set(raw["excluded"])
                    ca_out = CaOutput(
                        t=sess.time, regime=raw["regime"],
                        excluded=list(raw["excluded"]),
                        priority_set=list(raw["priority_set"]),
                        negotiation_set=list(raw["negotiation_set"]),
                        reasoning=f"[single_llm] {raw.get('reasoning', '')[:200]}",
                        fallback=fallback,
                    )
                    # Also log the macro choices as an SaOutput for parity.
                    log.sa_calls.append(SaOutput(
                        t=sess.time,
                        density_regime=raw.get("density_regime", "free_flow"),
                        queue_dynamics=raw.get("queue_dynamics", "balanced"),
                        legacy_stage="stable",
                        recommended_zeta2=raw["recommended_zeta2"],
                        bottleneck_lanes=raw.get("bottleneck_lanes", []),
                        reasoning="[single_llm macro]",
                        fallback=fallback,
                    ))
                else:
                    raise RuntimeError(f"unhandled baseline: {baseline}")

                log.t_ca_latency += (time.time() - t0)
                if fallback:
                    log.n_ca_fallback += 1
                log.ca_calls.append(ca_out)
                if verbose:
                    info = (f"|E|={len(ca_out.excluded)} "
                            f"|P|={len(ca_out.priority_set)} "
                            f"|N|={len(ca_out.negotiation_set)}"
                            if baseline == "single_llm"
                            else f"actions/revisions={len(direct_actions or override_actions)}"
                                 if baseline in ("llm_direct", "llm_override")
                                 else f"|b|>0: {sum(1 for v in pstate.external_bonuses.values() if abs(v) > 0.01)}")
                    print(f"  [t={t:4d}] {baseline} {info} {'[FB]' if fallback else ''}",
                          flush=True)

            # ---------------------------------------- per-step apply
            if baseline == "llm_direct":
                # Apply held action for each active CAV.
                for vid in sess.list_cavs_in_u_region():
                    if vid in direct_actions:
                        _apply_action(sess, vid, direct_actions[vid])
            elif baseline == "llm_override":
                # Apply final action (revision or MAPLE proposal).
                for vid in sess.list_cavs_in_u_region():
                    if vid in override_actions:
                        _apply_action(sess, vid, override_actions[vid])
            else:
                # llm_reward + single_llm: MAPLE backbone steps every step.
                if pol is not None:
                    pol.step(sess, pstate)

            # Aggregate step metrics with FIXED ζ₂ = 0.5 (see comment in
            # dama_runtime). Cross-method cong_cost is fair only with a
            # method-independent weighting.
            if sess.time >= cfg.warmup:
                dens_w, spd_w, _ = _mainline_state(sess)
                weave_mean_speed = sum(spd_w) / len(spd_w)
                cong = _ctotal_weave(sess, 0.5)
                cong_adapt = _ctotal_weave(sess, pstate.zeta2)
                log.per_step_metrics.append({
                    "t": sess.time,
                    "weave_density_mean": sum(dens_w) / len(dens_w),
                    "weave_speed_mean": weave_mean_speed,
                    "cong_cost": cong,
                    "cong_cost_adapt": cong_adapt,
                })
                log.cong_cost_series.append(cong)
                log.weave_mean_speed_series.append(weave_mean_speed)

        if pol is not None:
            log.override_attempts = getattr(pol, "override_attempts", 0)
            log.total_exclusion_ticks = getattr(pol, "total_exclusion_ticks", 0)

    return log
