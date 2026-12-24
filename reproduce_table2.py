"""Run a free SUMO demo or explicitly select an API-backed experiment."""
import math
import os
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src.sumo_env import (
    RunConfig, build_network, generate_route_file, generate_sumocfg,
    parse_tripinfo, parse_summary,
)
from src.scenarios import resolve_scenario
from src.dama_runtime import run_episode
from src.baseline_runtime import run_baseline_episode, BASELINES


METHODS = [
    # Non-LLM baseline (free, fast)
    "nlc",
    # LLM-in-loop framework baselines (paper §5.1)
    "llm_direct", "llm_override", "llm_reward",
    # DAMA-Full (ours), SUMO LC backbone
    "dama_on_sumo",
]
SEEDS = [11, 17, 23, 29, 31, 37, 41, 43, 47, 53]
DEFAULT_SCENARIO = "III"


def run_one(method: str, scenario: str, seed: int,
            sim_end: int, warmup: int, base_dir: Path,
            tag_prefix: str = "q1") -> dict:
    """Per-cell runner. `tag_prefix` separates sweeps' SUMO output files
    so concurrent sweeps don't race on tripinfo / summary XML."""
    offline = method == "demo"
    policy = "dama_on_sumo" if offline else method
    scen = resolve_scenario(scenario)
    extra = {k: v for k, v in scen.items() if k in (
        "demand_pattern", "incident_lane", "incident_start_s",
        "incident_duration_s", "ramp_start_veh_h", "ramp_end_veh_h",
        "ramp_duration_s", "low_veh_h", "high_veh_h", "period_s")}
    cfg = RunConfig(
        policy=policy,
        penetration=scen["penetration"],
        demand_scale=scen.get("demand_scale", scen.get("demand_veh_h", 12000) / 5300.0),
        seed=seed,
        sim_end=sim_end,
        flow_end=sim_end,
        warmup=warmup,
        output_tag=f"{tag_prefix}_scen{scenario}",
        extra=extra,
    )
    sumo_dir = base_dir / "sumo"
    configs_dir = base_dir / "configs"
    results_dir = base_dir / "results"
    for d in (sumo_dir, configs_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)
    net_path = sumo_dir / "weaving_ramp.net.xml"
    if not net_path.exists():
        net_path = build_network(sumo_dir)
    route_path = generate_route_file(cfg, sumo_dir)
    cfg_path, tripinfo_path, summary_path = generate_sumocfg(
        cfg, net_path, route_path, configs_dir, results_dir,
    )

    t_start = time.time()
    if method in BASELINES:
        log = run_baseline_episode(cfg, cfg_path, method,
                                    max_warmup_for_llm=warmup, verbose=False)
    else:
        log = run_episode(cfg, cfg_path, policy, offline=offline,
                          max_warmup_for_llm=warmup, verbose=False)
    wallclock = time.time() - t_start

    trip = parse_tripinfo(tripinfo_path)
    summ = parse_summary(summary_path)

    # Aggregate metrics matching paper Table 2.
    cong_series = log.cong_cost_series
    speed_series = log.weave_mean_speed_series
    cong_mean = sum(cong_series) / max(1, len(cong_series))
    speed_mean = sum(speed_series) / max(1, len(speed_series))
    # Deadlock proxy: fraction of post-warmup steps with weave-mean speed < 5 km/h.
    deadlock_frac = (sum(1 for s in speed_series if s < 5.0) / max(1, len(speed_series)))
    # κ̄^low-prio: rate of MAPLE proposing change inside an excluded set.
    kappa_low_prio = (log.override_attempts / max(1, log.total_exclusion_ticks)
                      if log.total_exclusion_ticks else 0.0)

    # Safety metrics (post-warmup).
    ttc_log = sorted(getattr(log, "min_ttc_log", []) or [])
    ttc_p5 = ttc_log[int(0.05 * len(ttc_log))] if ttc_log else None
    ttc_p10 = ttc_log[int(0.10 * len(ttc_log))] if ttc_log else None
    ttc_min = ttc_log[0] if ttc_log else None

    return {
        "method": method,
        "scenario": scenario,
        "sim_end": sim_end, "warmup": warmup,
        "seed": seed,
        "wallclock_s": round(wallclock, 1),
        "cong_cost_mean": round(cong_mean, 4),
        "throughput": int(trip["arrived"]),
        "weave_speed_mean": round(speed_mean, 2),
        "avg_time_loss": round(trip["avg_time_loss"], 2),
        "avg_halting": round(summ["avg_halting"], 2),
        "deadlock_frac": round(deadlock_frac, 3),
        "kappa_low_prio": round(kappa_low_prio, 3),
        # Safety metrics
        "n_collisions": int(getattr(log, "n_collisions", 0)),
        "n_emergency_brakes": int(getattr(log, "n_emergency_brakes", 0)),
        "ttc_p5_s": round(ttc_p5, 2) if ttc_p5 is not None else None,
        "ttc_p10_s": round(ttc_p10, 2) if ttc_p10 is not None else None,
        "ttc_min_s": round(ttc_min, 2) if ttc_min is not None else None,
        "n_sa_calls": len(log.sa_calls),
        "n_ca_calls": len(log.ca_calls),
        "n_sa_fallback": log.n_sa_fallback,
        "n_ca_fallback": log.n_ca_fallback,
        # v49 memory + reflection metrics
        "memory_size": len(getattr(log, "memory_episodes", [])),
        "n_reflect_fallback": getattr(log, "n_reflect_fallback", 0),
        "t_reflect_latency_s": round(getattr(log, "t_reflect_latency", 0.0), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=DEFAULT_SCENARIO)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11])
    ap.add_argument("--methods", nargs="+", choices=["demo"] + METHODS, default=["demo"])
    ap.add_argument("--sim-end", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--out-dir", default="results",
                    help="output directory for per-cell JSON metrics")
    ap.add_argument("--sweep", action="store_true", help="All five methods and ten seeds (paid API calls)")
    args = ap.parse_args()
    if args.sweep:
        args.methods, args.seeds = METHODS, SEEDS
    if not 0 <= args.warmup < args.sim_end:
        ap.error("Require 0 <= warmup < sim-end")
    if any(m not in ("demo", "nlc") for m in args.methods) and not os.environ.get("OPENAI_API_KEY"):
        ap.error("Set OPENAI_API_KEY for live methods, or use --methods demo nlc")
    try:
        resolve_scenario(args.scenario)
    except KeyError as error:
        ap.error(str(error))
    failed = 0

    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Order: cheap (non-LLM) first, expensive (LLM) last so we get the
    # baseline floor quickly even if API hiccups stop us mid-sweep.
    cheap = [m for m in args.methods if m == "nlc"]
    expensive = [m for m in args.methods if m not in cheap]
    methods_ordered = cheap + expensive

    total = len(methods_ordered) * len(args.seeds)
    done = 0
    skipped = 0
    t_start = time.time()
    for method in methods_ordered:
        for seed in args.seeds:
            cell_path = out_dir / f"{method}_scen{args.scenario}_s{seed}.json"
            if cell_path.exists():
                cached = json.loads(cell_path.read_text())
                if (cached.get("sim_end"), cached.get("warmup")) != (args.sim_end, args.warmup):
                    ap.error("Different cached episode settings. Select another --out-dir.")
                skipped += 1
                done += 1
                continue
            print(f"[{done+1:3d}/{total}] {method:14s} scenario={args.scenario} seed={seed} ...",
                  flush=True)
            try:
                row = run_one(method, args.scenario, seed,
                              sim_end=args.sim_end, warmup=args.warmup,
                              base_dir=HERE)
                row = {k: None if isinstance(v, float) and not math.isfinite(v) else v
                       for k, v in row.items()}
                cell_path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
                if any(row[k] for k in ("n_sa_fallback", "n_ca_fallback", "n_reflect_fallback")):
                    print("        Warning: model fallback used. Inspect the episode JSON.")
                done += 1
                t_elapsed = time.time() - t_start
                t_eta = (total - done) * (t_elapsed / max(1, done - skipped))
                print(f"        cong={row['cong_cost_mean']:.3f}  "
                      f"thr={row['throughput']}  "
                      f"speed={row['weave_speed_mean']:.1f}  "
                      f"halt={row['avg_halting']:.1f}  "
                      f"({row['wallclock_s']:.0f}s; ETA {t_eta/60:.0f}m)",
                      flush=True)
            except Exception as e:
                failed += 1
                print(f"        FAILED: {type(e).__name__}: {e}", flush=True)
                done += 1
                continue
    print(f"\n{done}/{total} cells, {skipped} skipped (already done). "
          f"Total {(time.time()-t_start)/60:.1f}min.", flush=True)


    if failed:
        raise SystemExit(f"{failed} episode(s) failed")


if __name__ == "__main__":
    main()
