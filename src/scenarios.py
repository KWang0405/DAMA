"""
v43 paper §5.1 Table 1 scenarios.

Episodes are 80 s in v43 (phase_2 used 1100 s); the 6 scenarios below
are the in-distribution sweep (Q1). OOD-style demand patterns and
zero-shot geometries (lane-drop, incident closure) used in v43 §5.4
are NOT yet implemented at this phase — they belong to Phase D.

The MAPLE SUMO network accepts (penetration, demand_scale) where
demand_scale multiplies a base per-second Bernoulli spawn probability
(base ≈ 5 300 veh/h aggregate). Paper demands are mapped to
demand_scale by linear interpolation.
"""

from __future__ import annotations

# Base aggregate demand at demand_scale = 1.0 is roughly 5 300 veh/h
# (sum of base probs 0.52 + 0.46 + 0.50 spawned per second ≈ 1.48 veh/s).
_BASE_VEH_H = 5300.0


def scale_for_demand(demand_veh_h: float) -> float:
    return round(demand_veh_h / _BASE_VEH_H, 3)


# Paper Table 7
SCENARIOS = {
    "I":   {"description": "Low demand",         "demand_veh_h":  7200, "penetration": 0.50},
    "II":  {"description": "Low penetration",    "demand_veh_h": 12000, "penetration": 0.30},
    "III": {"description": "Medium (training)",  "demand_veh_h": 12000, "penetration": 0.50},
    "IV":  {"description": "High penetration",   "demand_veh_h": 12000, "penetration": 0.80},
    "V":   {"description": "High demand",        "demand_veh_h": 15600, "penetration": 0.50},
    "VI":  {"description": "Peak demand",        "demand_veh_h": 18000, "penetration": 0.50},
}

for _k, _v in SCENARIOS.items():
    _v["demand_scale"] = scale_for_demand(_v["demand_veh_h"])


# Out-of-distribution (paper §4.2.3). For Phase 2 step 2 we'll model
# each with a scenario-specific `extra` dict and a route-generator hook.
OOD = {
    "OOD-1": {
        "description": "Ramp-up: demand 0 -> 15 000 veh/hr over 40 s",
        "penetration": 0.50,
        "demand_pattern": "ramp_up",
        "ramp_start_veh_h": 0,
        "ramp_end_veh_h": 15000,
        "ramp_duration_s": 40,
    },
    "OOD-2": {
        "description": "Pulse: demand alternates 5k / 15k veh/hr with 20 s period",
        "penetration": 0.50,
        "demand_pattern": "pulse",
        "low_veh_h": 5000,
        "high_veh_h": 15000,
        "period_s": 20,
    },
    "OOD-3": {
        "description": "Incident: weave_2 (leftmost fast lane) blocked 30 s",
        "penetration": 0.50,
        "demand_pattern": "stationary",
        "demand_veh_h": 12000,
        # weave_2 is the leftmost / fastest mainline lane in the weave
        # zone, away from both ramps. Blocking it forces through traffic
        # to merge down into lanes 0 and 1, which collide with on-ramp
        # merging flow --- the classic "stopped vehicle in fast lane"
        # incident pattern that produces real weave-zone congestion.
        "incident_lane": 2,
        "incident_start_s": 30,         # v43: fires within the 80 s episode
        "incident_duration_s": 30,
    },
    "OOD-LD": {
        # Approximation of paper Table 5 "lane drop" row. Same weaving
        # network as OOD-3 but the closure spans the entire 80 s
        # episode (not just t=30..60). The resulting steady-state
        # 3-lane regime is genuinely outside the MARL training
        # distribution: training never saw a sustained closure.
        "description": "Lane drop: weave_2 permanently blocked (zero-shot)",
        "penetration": 0.50,
        "demand_pattern": "stationary",
        "demand_veh_h": 12000,
        "incident_lane": 2,
        "incident_start_s": 0,          # block from t=0
        "incident_duration_s": 80,      # for the full episode
    },
}

# OOD scenarios also need demand_scale so the route generator can emit
# stationary flows at the paper's demand level.
for _k, _v in OOD.items():
    if _v.get("demand_pattern") == "stationary":
        _v["demand_scale"] = scale_for_demand(_v["demand_veh_h"])


def resolve_scenario(name: str) -> dict:
    """Canonical config dict for a paper scenario name."""
    if name in SCENARIOS:
        return {**SCENARIOS[name], "name": name}
    if name in OOD:
        return {**OOD[name], "name": name}
    raise KeyError(f"Unknown scenario: {name!r}")
