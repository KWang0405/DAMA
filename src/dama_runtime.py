"""
DAMA control loop (v49, paper §3.1 + §3.4 Reflection + §3.5 Memory + §3.6 three-set Z_k).

Three clocks:
  sim      : SUMO simulationStep at step_length = 1 s.
  CA       : Δt_CA = 5 s. At each CA tick we collect intent records
             {χ_i} from Π (intent.py) and call CA(M_k, {χ_i}) to get
             Z_k = (E_k, P_k, N_k). Between ticks E_k persists as an
             action mask.
  SA       : Δt_SA = 15 s = M · Δt_CA. At each SA tick we build
             O_k = (D_k, U_k, F_k) from the simulator and the
             feedback accumulated over the last M CA intervals.

Block F feedback per SA interval (v43-extended):
  e_k      : mean CA exclusion rate (|E|/|active|).
  p_k      : mean CA priority rate (|P|/|active|).
  n_k      : mean CA negotiation rate (|N|/|active|).
  κ^coop_k : fraction of priority-set CAVs that actually lane-changed.
  δv̄^D_k   : realised change in mainline weave mean speed.

Policies supported:
  dama      : full DAMA, LLM SA + LLM CA, three channels active.
  dama_det  : full DAMA, LLM SA + deterministic gate CA (no API).
  dama_s    : SA only (no E_k, empty P_k, empty N_k).
  dama_c    : CA only (fixed ζ_2 = 0.5).
  dama_e0   : full DAMA but E_k overridden to ∅.
  maple     : defer to external MAPLE policy (no SA/CA).
  default   : SUMO default lane change, no DAMA layer.
  nlc       : no lane change allowed (force-stay all CAVs).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .sumo_env import (
    SumoSession, RunConfig, CONTROL_ZONE_END,
    MAINLINE_LANES, MAINLINE_EDGES, FREE_FLOW_SPEED_KMH, LANE_CAPACITY,
)
from .sa_client import call_sa as call_sa_llm, project_legacy_stage, LEGACY_STAGES
from .ca_client import call_ca as call_ca_llm, regime_from_zeta2
from .smm_gate import call_ca_det
from .intent import compute_intents
from .memory import Memory, Episode, format_memory_block
from .reflection import call_reflection
from .policies import (
    build_policy, PolicyState,
    _downstream_lane_costs, _upstream_flow_estimate,  # used for cost metric
)


def _ctotal_weave(sess: SumoSession, zeta2: float) -> float:
    """Compute Σ_n (ζ₁·C^down_n + ζ₂·C^up_n) on the weave edge at the
    current step (paper Eq. 5). ζ₂ reflects the SA posture currently in
    effect (for MAPLE baseline this is 0.5)."""
    zeta1 = 1.0 - zeta2
    _, _, q_veh_h, c_down_list = _downstream_lane_costs(sess.conn)
    q_up = _upstream_flow_estimate(sess.conn)
    total = 0.0
    for n in range(MAINLINE_LANES):
        c_down_n = c_down_list[n]
        c_up_n = max(q_up[n] - q_veh_h[n], 0.0)
        total += zeta1 * c_down_n + zeta2 * c_up_n
    return total

DELTA_CA = 5      # seconds
DELTA_SA = 15
M = DELTA_SA // DELTA_CA   # 3
T_WINDOW = 6      # SA trajectory length
F_HORIZON = 3     # Block F history length (SA intervals)


@dataclass
class SaOutput:
    t: float
    density_regime: str
    queue_dynamics: str
    legacy_stage: str
    recommended_zeta2: float
    bottleneck_lanes: list[int]
    reasoning: str
    fallback: bool
    # v49 per-lane refinement: list of {lane, regime, dynamics, role}.
    # Empty list when SA hasn't been called yet or fallback path triggered
    # without per_lane synthesis (rare; sa_client always synthesises).
    per_lane_state: list[dict] = field(default_factory=list)
    per_lane_warning: str | None = None


@dataclass
class CaOutput:
    t: float
    regime: str
    excluded: list[str]
    priority_set: list[str]
    negotiation_set: list[str]   # v43 N_k
    reasoning: str
    fallback: bool


@dataclass
class IntervalFeedback:
    """Per-CA-interval feedback accumulated over Δt_CA seconds."""
    n_active: int = 0
    n_excluded: int = 0
    n_priority: int = 0
    n_negotiation: int = 0           # v43 N_k size
    n_priority_cooperated: int = 0   # priority-set CAVs that lane-changed


@dataclass
class EpisodeLog:
    cfg: RunConfig
    sa_calls: list[SaOutput] = field(default_factory=list)
    ca_calls: list[CaOutput] = field(default_factory=list)
    per_step_metrics: list[dict] = field(default_factory=list)
    # Cumulative counters
    t_sa_latency: float = 0.0
    t_ca_latency: float = 0.0
    t_reflect_latency: float = 0.0
    n_sa_fallback: int = 0
    n_ca_fallback: int = 0
    n_reflect_fallback: int = 0
    # v49 memory log: serialized list of episodes the runtime wrote.
    memory_episodes: list[dict] = field(default_factory=list)
    # Paper Table 4 metrics (populated by runtime).
    cong_cost_series: list[float] = field(default_factory=list)
    weave_mean_speed_series: list[float] = field(default_factory=list)
    # κ̄^low-prio = MARL override attempts / exclusion ticks (from policy).
    override_attempts: int = 0
    total_exclusion_ticks: int = 0
    # Safety metrics (post-warmup only).
    n_collisions: int = 0          # cumulative colliding-vehicle count
    n_emergency_brakes: int = 0    # cumulative count of accel < -3.0 m/s^2 events
    min_ttc_log: list[float] = field(default_factory=list)  # min TTC per step


# -------------------------------------------------------------- Block builders

def _lane_shape(series):
    if len(series) < 2 or all(v == 0 for v in series):
        return "flat"
    first, last = series[0], series[-1]
    delta = last - first
    if abs(delta) < 0.001 * len(series):
        return "flat"
    return "rising" if delta > 0 else "falling"


def _speed_shape(series):
    if len(series) < 2:
        return "flat"
    first, last = series[0], series[-1]
    delta = last - first
    if abs(delta) < 2.0:
        return "flat"
    return "rising" if delta > 0 else "falling"


def build_block_d(density_history: list[list[float]],
                  speed_history: list[list[float]],
                  current_speed_std: list[float]) -> str:
    """density/speed histories are lists of T frames, each a per-lane list."""
    lines = ["--- Block D (downstream pattern, last T=6 steps) ---"]
    T = len(density_history)
    assert T == len(speed_history) and T > 0
    n_lanes = len(density_history[0])
    for lane in range(n_lanes):
        dens = [density_history[t][lane] for t in range(T)]
        spd = [speed_history[t][lane] for t in range(T)]
        n_avg = sum(d * 420.0 for d in dens) / T  # concurrent ≈ ρ·L(weave)
        sparse = n_avg < 2.0
        dshape = _lane_shape(dens)
        sshape = _speed_shape(spd)
        tag = " [SPARSE -- low confidence, downweight]" if sparse else ""
        stop_and_go = current_speed_std[lane] > 10.0
        sg_tag = " (stop-and-go)" if stop_and_go else " (uniform)"
        lines.append(
            f"Lane {lane} (mainline, n_avg={n_avg:.1f}):{tag}\n"
            f"  summary: density {dshape} at {dens[-1]:.4f} veh/m, "
            f"speed {sshape} at {spd[-1]:.1f} km/h, "
            f"speed_std={current_speed_std[lane]:.1f}{sg_tag}\n"
            f"  density=  {[round(x, 4) for x in dens]}\n"
            f"  speed=    {[round(x, 1) for x in spd]}"
        )
    return "\n".join(lines)


def build_block_u(mainline_g: list[float], on_ramp_g: float) -> str:
    parts = []
    for i, g in enumerate(mainline_g):
        parts.append(f"lane {i} (mainline): g={g:+.3f}")
    parts.append(f"on_ramp: g={on_ramp_g:+.3f}")
    return ("--- Block U (upstream pressure, current step) ---\n"
            f"  {' ; '.join(parts)}\n"
            f"  derived: sum(mainline g) = {sum(mainline_g):+.3f} veh/s, "
            f"sum(on_ramp g) = {on_ramp_g:+.3f} veh/s")


def build_block_f(history: list[dict]) -> str:
    if not history:
        return "--- Block F (control feedback) ---\n  [] (no history; RULE F5 -- decide from D and U)"
    lines = ["--- Block F (control feedback, H=3, most-recent first) ---"]
    for idx, h in enumerate(history[:F_HORIZON]):
        lines.append(
            f"  index {idx} (k-{idx+1}): "
            f"prev_regime={h['prev_regime']}, "
            f"prev_dynamics={h['prev_dynamics']}, "
            f"prev_zeta2={h['prev_zeta2']:.2f}, "
            f"ca_exclusion_rate={h['e']:.2f}, "
            f"ca_priority_rate={h['p']:.2f}, "
            f"ca_negotiation_rate={h.get('n', 0.0):.2f}, "
            f"ca_cooperation_rate={h['coop']:.2f}, "
            f"realised_dv_down={h['dv_down']:+.2f}"
        )
    return "\n".join(lines)


# -------------------------------------------------------------- Core loop

def _mainline_state(sess: SumoSession) -> tuple[list[float], list[float], list[float]]:
    """Return (density[3], mean_speed[3], speed_std[3]) on the weave edge."""
    dens, spd, _ = sess.lane_state("weave", MAINLINE_LANES)
    std = [sess.lane_speed_std("weave", i) for i in range(MAINLINE_LANES)]
    return dens, spd, std


def _mainline_inflow_gaps(sess: SumoSession) -> tuple[list[float], float]:
    """Per-main-lane net inflow (veh/s) across U–D boundary + on-ramp."""
    q_main_in = sess.mainline_inflow("main_in")
    q_weave = sess.mainline_inflow("weave")
    # Approximate per-lane g = q_in(main_in lane i) - q_out(weave lane i).
    g_main = [q_main_in[i] - q_weave[i] for i in range(MAINLINE_LANES)]
    # On-ramp inflow (all into lane 0 of weave).
    ramp, ramp_total = sess.on_ramp_flow_per_main_lane()
    # Add ramp contribution to lane 0 g.
    g_main[0] += ramp[0]
    return g_main, ramp_total


def _apply_exclusions(sess: SumoSession, excluded: Iterable[str], prev_excluded: Iterable[str]) -> None:
    """Force-stay on newly excluded, release previously excluded that are no longer in E_k."""
    exc = set(excluded)
    prev = set(prev_excluded)
    for vid in exc - prev:
        sess.force_stay(vid)
    for vid in prev - exc:
        sess.release_stay(vid)


def _detect_priority_cooperated(sess: SumoSession, priority_at_tick: set[str],
                                lane_at_tick: dict[str, int]) -> int:
    """Count priority-set CAVs whose lane index has changed since the tick was issued."""
    cooperated = 0
    active = set(sess.conn.vehicle.getIDList())
    for vid in priority_at_tick:
        if vid not in active:
            continue
        now_lane = sess.conn.vehicle.getLaneIndex(vid)
        if now_lane != lane_at_tick.get(vid, now_lane):
            cooperated += 1
    return cooperated


def run_episode(cfg: RunConfig, cfg_path: Path, policy: str,
                sa_history: list[dict] | None = None,
                max_warmup_for_llm: int = 15,
                verbose: bool = False,
                sa_stub: dict | None = None, offline: bool = False) -> EpisodeLog:
    """Run one full SUMO episode under `policy`, logging per-tick decisions.

    `sa_history` : optional Block F seed.
    `sa_stub`    : if provided, replace every SA call with this fixed
                   macro-state. Useful for offline debugging / Phase A
                   validation when the LLM SA path is unavailable.
                   Expected keys: density_regime, queue_dynamics,
                   legacy_stage, recommended_zeta2, bottleneck_lanes."""
    log = EpisodeLog(cfg=cfg)
    sa_hist: list[dict] = list(sa_history or [])
    y_sa: SaOutput | None = None
    prev_excluded: set[str] = set()
    # Per-SA-window accumulators
    sa_window: list[IntervalFeedback] = []
    # v49 memory + reflection state
    if offline:
        sa_stub = {"density_regime": "congested", "queue_dynamics": "forming",
                   "recommended_zeta2": 0.75, "bottleneck_lanes": [0]}
    memory = Memory()
    sa_interval_idx: int = 0   # k counter, increments at each SA tick
    pending_episode_for_reflection: dict | None = None   # (M, Z, k) waiting on F
    use_v49 = not offline and policy in ("dama", "dama_e0", "dama_on_sumo",
                         "dama_c_on_sumo", "dama_e0_on_sumo")  # only LLM CA paths benefit; det/no-LLM paths skip
    # Trajectory buffers (rolling last T frames, 1 Hz sampling).
    dens_traj: list[list[float]] = []
    spd_traj: list[list[float]] = []
    # For feedback: snapshot of weave speed at SA call start.
    last_weave_speed_at_sa: float | None = None
    # Base policy + DAMA composition state (E_k, P_k, ζ2).
    pol = build_policy(policy, cfg.penetration)
    pstate = PolicyState(zeta2=0.5)
    # Whether this policy uses SA / CA.
    uses_sa = policy in ("dama", "dama_det", "dama_s", "dama_e0", "dama_on_sumo",
                         "dama_s_on_sumo", "dama_e0_on_sumo")
    uses_ca = policy in ("dama", "dama_det", "dama_c", "dama_e0", "dama_on_sumo",
                         "dama_c_on_sumo", "dama_e0_on_sumo")

    # OOD-3 incident: block a weave lane for incident_duration_s.
    incident_lane = cfg.extra.get("incident_lane") if cfg.extra else None
    incident_start = cfg.extra.get("incident_start_s") if cfg.extra else None
    incident_duration = cfg.extra.get("incident_duration_s") if cfg.extra else None
    incident_end = (incident_start + incident_duration
                    if incident_start is not None and incident_duration is not None
                    else None)
    incident_active = False
    weave_speed_limit_ms = 25.0  # paper network uses 25 m/s (90 km/h) on weave

    # Anomaly-triggered SA interrupt: when ANY weave lane speed drops
    # by more than ANOMALY_DROP_KMH between adjacent 1-second samples,
    # fire SA out-of-cycle. Per-lane detection catches single-lane
    # incidents (e.g. OOD-3 lane block) where the weave mean would only
    # dip modestly because other lanes stay fluid.
    ANOMALY_DROP_KMH = 15.0
    prev_weave_per_lane_kmh: list[float] | None = None
    force_sa_next = False
    last_sa_at: float = -1e9   # seconds; prevents re-entry if we just called SA

    with SumoSession(cfg, cfg_path) as sess:
        while sess.time < cfg.sim_end:
            sess.step()
            t = int(sess.time)

            # Safety metrics (post-warmup, per simulation step).
            if t >= cfg.warmup:
                # (a) Collisions: vehicles flagged as colliding this step.
                try:
                    log.n_collisions += sess.conn.simulation.getCollidingVehiclesNumber()
                except Exception:
                    pass
                # (b) Emergency brakes: count CAVs with accel < -3.0 m/s^2.
                # SUMO's getAcceleration is in m/s^2 (negative = deceleration).
                # Threshold -3.0 mirrors the AASHTO comfortable-deceleration
                # boundary used in driver-behaviour studies.
                try:
                    veh_ids = sess.conn.vehicle.getIDList()
                    n_brk = 0
                    min_ttc = float("inf")
                    for vid in veh_ids:
                        a = sess.conn.vehicle.getAcceleration(vid)
                        if a < -3.0:
                            n_brk += 1
                        # (c) Min TTC: time-to-collision with leader, if any.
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

            # OOD-3 incident: apply / release lane blockage by setting
            # max speed on the target weave lane. 0.1 m/s = effectively
            # blocked (vehicles crawl and back up upstream).
            if incident_lane is not None and incident_start is not None and incident_end is not None:
                lane_id = f"weave_{incident_lane}"
                should_block = (incident_start <= t < incident_end)
                if should_block and not incident_active:
                    sess.conn.lane.setMaxSpeed(lane_id, 0.1)
                    incident_active = True
                    if verbose:
                        print(f"  [t={t:4d}] INCIDENT START: block {lane_id}", flush=True)
                elif not should_block and incident_active:
                    sess.conn.lane.setMaxSpeed(lane_id, weave_speed_limit_ms)
                    incident_active = False
                    if verbose:
                        print(f"  [t={t:4d}] INCIDENT END: release {lane_id}", flush=True)

            # Collect D-region state at ~1 Hz for trajectory buffer.
            dens, spd, _ = _mainline_state(sess)
            dens_traj.append(dens)
            spd_traj.append(spd)
            if len(dens_traj) > T_WINDOW:
                dens_traj = dens_traj[-T_WINDOW:]
                spd_traj = spd_traj[-T_WINDOW:]

            # Anomaly detector: fire SA out-of-cycle if ANY weave lane's
            # speed drops by > ANOMALY_DROP_KMH in the last 1 s. Per-lane
            # check so lane-specific incidents (e.g. OOD-3) trigger.
            if (prev_weave_per_lane_kmh is not None
                    and uses_sa and t >= max_warmup_for_llm
                    and t - last_sa_at >= 3.0):
                max_drop = max((prev_weave_per_lane_kmh[i] - spd[i])
                               for i in range(MAINLINE_LANES))
                if max_drop > ANOMALY_DROP_KMH:
                    force_sa_next = True
                    if verbose:
                        print(f"  [t={t:4d}] anomaly: per-lane drop {max_drop:.1f} km/h → force SA",
                              flush=True)
            prev_weave_per_lane_kmh = list(spd)

            # --- SA tick -----------------------------------------------
            sa_fires = force_sa_next or (t > 0 and t % DELTA_SA == 0)
            if sa_fires and t >= max_warmup_for_llm and uses_sa:
                # Step 1: compute realized feedback F for the just-finished
                # SA window (if any). This is used both for sa_hist Block F
                # (legacy v43 path) and for v49 reflection input.
                F_record: dict | None = None
                if y_sa is not None and sa_window:
                    mean_e = sum(f.n_excluded / max(f.n_active, 1) for f in sa_window) / len(sa_window)
                    mean_p = sum(f.n_priority / max(f.n_active, 1) for f in sa_window) / len(sa_window)
                    mean_n = sum(f.n_negotiation / max(f.n_active, 1) for f in sa_window) / len(sa_window)
                    mean_coop = 0.0
                    total_priority = sum(f.n_priority for f in sa_window)
                    if total_priority > 0:
                        mean_coop = sum(f.n_priority_cooperated for f in sa_window) / total_priority
                    cur_weave = sum(_mainline_state(sess)[1]) / MAINLINE_LANES
                    dv_down = cur_weave - (last_weave_speed_at_sa if last_weave_speed_at_sa is not None else cur_weave)
                    F_record = {
                        "cooperation_rate": mean_coop,
                        "dv_down": dv_down,
                        "exclusion_rate": mean_e,
                        "priority_rate": mean_p,
                        "negotiation_rate": mean_n,
                    }
                    sa_hist.insert(0, {
                        "prev_regime": y_sa.density_regime,
                        "prev_dynamics": y_sa.queue_dynamics,
                        "prev_zeta2": y_sa.recommended_zeta2,
                        "e": mean_e, "p": mean_p, "n": mean_n,
                        "coop": mean_coop, "dv_down": dv_down,
                    })
                    sa_hist = sa_hist[:F_HORIZON]

                # Step 2 (v49): reflect + memory write BEFORE the SA call,
                # so retrieval surfaces the new diagnosis on this same tick.
                if use_v49 and pending_episode_for_reflection is not None and F_record is not None:
                    M_prev = pending_episode_for_reflection["M"]
                    Z_prev_stats = pending_episode_for_reflection["Z"]
                    k_prev = pending_episode_for_reflection["k"]
                    t_prev = pending_episode_for_reflection["t"]
                    t0 = time.time()
                    rho = call_reflection(M_prev, Z_prev_stats, F_record, k=sa_interval_idx)
                    log.t_reflect_latency += (time.time() - t0)
                    if rho.get("fallback"):
                        log.n_reflect_fallback += 1
                    memory.append(Episode(
                        k=k_prev, t=t_prev,
                        M=M_prev, Z=Z_prev_stats, F=F_record,
                        rho_SA=rho["rho_SA"], rho_CA=rho["rho_CA"],
                    ))
                    pending_episode_for_reflection = None
                    if verbose:
                        print(f"  [t={t:4d}] REF -> rho_SA={rho['rho_SA']['verdict']} "
                              f"rho_CA={rho['rho_CA']['verdict']} (mem_size={len(memory)})",
                              flush=True)

                # Step 3: build prompt blocks (D, U, F) using updated sa_hist.
                _, _, std_now = _mainline_state(sess)
                g_main, g_ramp = _mainline_inflow_gaps(sess)
                block_d = build_block_d(dens_traj, spd_traj, std_now)
                block_u = build_block_u(g_main, g_ramp)
                block_f = build_block_f(sa_hist)
                user_input = "\n\n".join([block_d, block_u, block_f])

                # Step 4 (v49): retrieve Block H from memory.
                memory_block_sa = None
                if use_v49 and len(memory) > 0:
                    retrieved = memory.retrieve_for_sa(n=3)
                    memory_block_sa = format_memory_block(retrieved, for_agent="sa")

                # Step 5: SA call.
                t0 = time.time()
                if sa_stub is not None:
                    stub_regime = sa_stub.get("density_regime", "free_flow")
                    stub_dynamics = sa_stub.get("queue_dynamics", "balanced")
                    stub_bn = list(sa_stub.get("bottleneck_lanes", []))
                    stub_per_lane = sa_stub.get("per_lane_state")
                    if stub_per_lane is None:
                        # Synthesise from aggregate so the rest of the
                        # pipeline always sees a populated per_lane_state.
                        from src.sa_client import _derive_per_lane_from_aggregate
                        stub_per_lane = _derive_per_lane_from_aggregate(
                            stub_regime, stub_dynamics, stub_bn,
                        )
                    raw = {
                        "density_regime": stub_regime,
                        "queue_dynamics": stub_dynamics,
                        "recommended_zeta2": float(sa_stub.get("recommended_zeta2", 0.5)),
                        "bottleneck_lanes": stub_bn,
                        "per_lane_state": stub_per_lane,
                        "per_lane_warning": None,
                        "reasoning": "STUB_SA",
                        "fallback": False,
                    }
                else:
                    raw = call_sa_llm(user_input, memory_block=memory_block_sa)
                log.t_sa_latency += (time.time() - t0)
                if raw["fallback"]:
                    log.n_sa_fallback += 1
                prev_stage = y_sa.legacy_stage if y_sa else None
                legacy = project_legacy_stage(raw["density_regime"], raw["queue_dynamics"], prev_stage)
                y_sa_new = SaOutput(
                    t=sess.time,
                    density_regime=raw["density_regime"],
                    queue_dynamics=raw["queue_dynamics"],
                    legacy_stage=legacy,
                    recommended_zeta2=raw["recommended_zeta2"],
                    bottleneck_lanes=[int(x) for x in raw["bottleneck_lanes"] if isinstance(x, int) or str(x).isdigit()],
                    reasoning=raw["reasoning"],
                    fallback=raw["fallback"],
                    per_lane_state=list(raw.get("per_lane_state") or []),
                    per_lane_warning=raw.get("per_lane_warning"),
                )
                log.sa_calls.append(y_sa_new)

                # Step 6: post-SA bookkeeping.
                last_weave_speed_at_sa = sum(_mainline_state(sess)[1]) / MAINLINE_LANES
                sa_window.clear()
                y_sa = y_sa_new
                if use_v49:
                    sa_interval_idx += 1
                    # Stash the new M for the NEXT reflection cycle. Z is
                    # filled in at the next CA tick (we average it across
                    # the interval).
                    pending_episode_for_reflection = {
                        "k": sa_interval_idx,
                        "t": sess.time,
                        "M": {
                            "density_regime": y_sa.density_regime,
                            "queue_dynamics": y_sa.queue_dynamics,
                            "legacy_stage": y_sa.legacy_stage,
                            "recommended_zeta2": y_sa.recommended_zeta2,
                            "bottleneck_lanes": list(y_sa.bottleneck_lanes),
                            "per_lane_state": list(y_sa.per_lane_state),
                            "reasoning": y_sa.reasoning,
                        },
                        "Z": {                # CA stats accumulator; filled by CA tick
                            "regime": "bal",
                            "excluded_frac": 0.0,
                            "priority_frac": 0.0,
                            "negotiation_frac": 0.0,
                            "_n_ca_ticks": 0,
                        },
                    }
                # Sync SA's ζ2 into policy state.
                pstate.zeta2 = y_sa.recommended_zeta2
                last_sa_at = float(t)
                anomaly_fired = force_sa_next and (t % DELTA_SA != 0)
                force_sa_next = False
                if verbose and anomaly_fired:
                    print(f"  [t={t:4d}] SA (anomaly-triggered)", flush=True)
                if verbose:
                    print(f"  [t={t:4d}] SA  -> regime={y_sa.density_regime[:4]} "
                          f"dyn={y_sa.queue_dynamics[:4]} stage={y_sa.legacy_stage} "
                          f"z2={y_sa.recommended_zeta2:.2f} bn={y_sa.bottleneck_lanes} "
                          f"{'[FB]' if y_sa.fallback else ''}", flush=True)

            # --- CA tick -----------------------------------------------
            if t > 0 and t % DELTA_CA == 0 and t >= max_warmup_for_llm and uses_ca:
                active_cavs = sess.list_cavs_in_u_region()
                if policy in ("dama_c", "dama_c_on_sumo"):
                    # CA-only ablation: SA disabled, use fixed ζ2 = 0.5
                    # and a neutral per_lane_state (every lane neutral).
                    from src.sa_client import _derive_per_lane_from_aggregate
                    y_for_ca = {
                        "legacy_stage": "stable",
                        "bottleneck_lanes": [],
                        "recommended_zeta2": 0.5,
                        "per_lane_state": _derive_per_lane_from_aggregate(
                            "free_flow", "balanced", [],
                        ),
                    }
                elif y_sa is not None:
                    y_for_ca = {
                        "legacy_stage": y_sa.legacy_stage,
                        "bottleneck_lanes": y_sa.bottleneck_lanes,
                        "recommended_zeta2": y_sa.recommended_zeta2,
                        "per_lane_state": list(y_sa.per_lane_state),
                    }
                else:
                    # No SA signal yet → use fallback.
                    from src.sa_client import _derive_per_lane_from_aggregate
                    y_for_ca = {
                        "legacy_stage": "stable",
                        "bottleneck_lanes": [],
                        "recommended_zeta2": 0.5,
                        "per_lane_state": _derive_per_lane_from_aggregate(
                            "free_flow", "balanced", [],
                        ),
                    }
                # v43: χ_i are produced by Π (MaplePolicy) as side-output
                # via intent.py. Each chi carries the spatial fields plus
                # an `intent` block (desired_action, target_lane,
                # decision_margin, feasible, self_confidence).
                cavs_ctx = compute_intents(sess, cfg.penetration, pstate.zeta2)
                ca_hist_for_prompt = [
                    {"prev_regime": h.get("prev_regime", "bal"),
                     "prev_excluded_frac": h.get("e", 0.0),
                     "prev_priority_frac": h.get("p", 0.0),
                     "prev_negotiation_frac": h.get("n", 0.0)}
                    for h in sa_hist[:F_HORIZON]
                ]
                # v49: retrieve Block H for CA
                memory_block_ca = None
                if use_v49 and len(memory) > 0:
                    retrieved = memory.retrieve_for_ca(
                        current_zeta2=y_for_ca["recommended_zeta2"],
                        current_stage=y_for_ca["legacy_stage"],
                        n_recent=2, n_similar=1,
                    )
                    memory_block_ca = format_memory_block(retrieved, for_agent="ca")
                t0 = time.time()
                if offline or policy == "dama_det":
                    ca_raw = call_ca_det(y_for_ca, cavs_ctx, ca_hist_for_prompt)
                else:
                    ca_raw = call_ca_llm(y_for_ca, cavs_ctx, ca_hist_for_prompt,
                                          memory_block=memory_block_ca)
                # call_ca_det / call_ca_llm both return v43 dicts with
                # negotiation_set; older 2-set fallbacks default to [].
                ca_raw.setdefault("negotiation_set", [])
                log.t_ca_latency += (time.time() - t0)
                if ca_raw["fallback"]:
                    log.n_ca_fallback += 1
                # DAMA-E0: override E_k to empty (still keep P_k and N_k).
                if policy in ("dama_e0", "dama_e0_on_sumo"):
                    ca_raw["excluded"] = []
                # DAMA-S: SA-only → all three sets empty.
                if policy in ("dama_s", "dama_s_on_sumo"):
                    ca_raw["excluded"] = []
                    ca_raw["priority_set"] = []
                    ca_raw["negotiation_set"] = []
                # κ_E action-mask cap: trim excluded to |excluded|/|active| ≤ κ_E.
                # Default κ_E=0.20 matches the CA prompt's stated cap; can be
                # overridden via env var DAMA_KAPPA_E for hyperparameter sweep.
                _kappa_e = float(os.environ.get("DAMA_KAPPA_E", "0.20"))
                _max_excl = int(_kappa_e * max(len(active_cavs), 1))
                if len(ca_raw["excluded"]) > _max_excl:
                    ca_raw["excluded"] = list(ca_raw["excluded"])[:_max_excl]
                ca_out = CaOutput(
                    t=sess.time,
                    regime=ca_raw["regime"],
                    excluded=list(ca_raw["excluded"]),
                    priority_set=list(ca_raw["priority_set"]),
                    negotiation_set=list(ca_raw["negotiation_set"]),
                    reasoning=ca_raw["reasoning"],
                    fallback=ca_raw["fallback"],
                )
                log.ca_calls.append(ca_out)

                # Apply masking via SUMO setLaneChangeMode
                _apply_exclusions(sess, ca_out.excluded, prev_excluded)
                prev_excluded = set(ca_out.excluded)

                # Sync (E_k, P_k, N_k) into policy state.
                pstate.excluded = set(ca_out.excluded)
                pstate.priority_set = set(ca_out.priority_set)
                pstate.negotiation_set = set(ca_out.negotiation_set)

                # Compute priority_dir per P_k CAV from intent.target_lane
                # vs current lane (paper §3.6: "executing the prioritized
                # action"). MAPPO V3 reads this as the priority_dir obs feature.
                priority_dir_map: dict[str, int] = {}
                chi_by_id = {c["id"]: c for c in cavs_ctx}
                for vid in ca_out.priority_set:
                    chi = chi_by_id.get(vid)
                    if not chi:
                        continue
                    intent = chi.get("intent", {})
                    target = intent.get("target_lane")
                    cur = chi.get("lane")
                    if target is None or cur is None:
                        continue
                    if target > cur:
                        priority_dir_map[vid] = +1
                    elif target < cur:
                        priority_dir_map[vid] = -1
                pstate.priority_dir = priority_dir_map

                # Record priority-set lane indices at issue time (for κ^coop).
                interval = IntervalFeedback(
                    n_active=len(active_cavs),
                    n_excluded=len(ca_out.excluded),
                    n_priority=len(ca_out.priority_set),
                    n_negotiation=len(ca_out.negotiation_set),
                )
                # Snapshot priority CAVs' current lanes for later κ^coop.
                interval._priority_set = set(ca_out.priority_set)  # noqa
                interval._lane_snapshot = {  # noqa
                    v: sess.conn.vehicle.getLaneIndex(v)
                    for v in ca_out.priority_set
                    if v in sess.conn.vehicle.getIDList()
                }
                sa_window.append(interval)

                # v49: running average of CA schedule stats for the
                # pending reflection episode. We use the latest regime
                # label (CA may oscillate within an SA interval but the
                # final tick is most informative).
                if use_v49 and pending_episode_for_reflection is not None:
                    pe = pending_episode_for_reflection["Z"]
                    n_active = max(len(active_cavs), 1)
                    e_frac = len(ca_out.excluded) / n_active
                    p_frac = len(ca_out.priority_set) / n_active
                    n_frac = len(ca_out.negotiation_set) / n_active
                    n_ticks_prev = pe["_n_ca_ticks"]
                    n_ticks_new = n_ticks_prev + 1
                    pe["excluded_frac"] = (pe["excluded_frac"] * n_ticks_prev + e_frac) / n_ticks_new
                    pe["priority_frac"] = (pe["priority_frac"] * n_ticks_prev + p_frac) / n_ticks_new
                    pe["negotiation_frac"] = (pe["negotiation_frac"] * n_ticks_prev + n_frac) / n_ticks_new
                    pe["regime"] = ca_out.regime
                    pe["_n_ca_ticks"] = n_ticks_new
                if verbose:
                    print(f"  [t={t:4d}] CA  -> regime={ca_out.regime:8s} "
                          f"|E|={len(ca_out.excluded)} |P|={len(ca_out.priority_set)} "
                          f"|N|={len(ca_out.negotiation_set)} "
                          f"{'[FB]' if ca_out.fallback else ''}", flush=True)

            # Base policy runs every simulation step (MAPLE / rules / NLC / default).
            pol.step(sess, pstate)

            # Check κ^coop opportunistically for the latest CA interval
            if policy in ("dama", "dama_det", "dama_c", "dama_e0", "dama_on_sumo",
                          "dama_c_on_sumo", "dama_e0_on_sumo") and sa_window:
                latest = sa_window[-1]
                # Re-check priority-set cooperation this step.
                n_coop = _detect_priority_cooperated(
                    sess,
                    getattr(latest, "_priority_set", set()),
                    getattr(latest, "_lane_snapshot", {}),
                )
                if n_coop > latest.n_priority_cooperated:
                    latest.n_priority_cooperated = n_coop

            # Aggregate step metrics (for throughput/cost post hoc).
            # cong_cost uses a FIXED ζ₂ = 0.5 so the metric is comparable
            # across methods that adapt ζ₂ (DAMA, Single-LLM) and methods
            # that don't (NLC, Pure SUMO, LLM baselines). Diagnostic
            # adaptive cong is logged separately as `cong_cost_adapt`.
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

        # Episode finished; pull κ̄^low-prio counters from the base policy.
        log.override_attempts = getattr(pol, "override_attempts", 0)
        log.total_exclusion_ticks = getattr(pol, "total_exclusion_ticks", 0)
        # v49: serialize memory episodes for offline analysis.
        if use_v49:
            log.memory_episodes = memory.serialize()

    return log


def dump_log(log: EpisodeLog, out_path: Path) -> None:
    out = {
        "policy": log.cfg.policy,
        "penetration": log.cfg.penetration,
        "demand_scale": log.cfg.demand_scale,
        "seed": log.cfg.seed,
        "sim_end": log.cfg.sim_end,
        "t_sa_latency_s": round(log.t_sa_latency, 2),
        "t_ca_latency_s": round(log.t_ca_latency, 2),
        "t_reflect_latency_s": round(log.t_reflect_latency, 2),
        "n_sa_fallback": log.n_sa_fallback,
        "n_ca_fallback": log.n_ca_fallback,
        "n_reflect_fallback": log.n_reflect_fallback,
        "memory_size": len(log.memory_episodes),
        "memory_episodes": log.memory_episodes,
        "sa_calls": [
            {
                "t": s.t, "density_regime": s.density_regime,
                "queue_dynamics": s.queue_dynamics,
                "legacy_stage": s.legacy_stage,
                "recommended_zeta2": s.recommended_zeta2,
                "bottleneck_lanes": s.bottleneck_lanes,
                "per_lane_state": s.per_lane_state,
                "per_lane_warning": s.per_lane_warning,
                "reasoning": s.reasoning, "fallback": s.fallback,
            }
            for s in log.sa_calls
        ],
        "ca_calls": [
            {
                "t": c.t, "regime": c.regime,
                "excluded": c.excluded,
                "priority_set": c.priority_set,
                "negotiation_set": c.negotiation_set,
                "reasoning": c.reasoning, "fallback": c.fallback,
            }
            for c in log.ca_calls
        ],
        "per_step_metrics": log.per_step_metrics[-300:],  # tail only (debug)
    }
    out_path.write_text(json.dumps(out, indent=2))
