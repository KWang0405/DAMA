"""
SUMO environment wrapper for DAMA Phase 2.

Adapted from ../../path_plan322/experiments/run_sumo_maple.py. The
weaving-ramp geometry matches the paper's setup (3 mainline lanes,
1 on-ramp, 1 off-ramp; upstream 500 m + weave 420 m + downstream
560 m). This module exposes:

  build_network()          : idempotently generates the .net.xml.
  generate_route_file(cfg) : writes the .rou.xml for a given scenario.
  generate_sumocfg(...)    : writes the .sumocfg with tripinfo/summary
                             outputs.
  SumoSession              : context-manager wrapping TraCI connect +
                             simulationStep loop with helpers for
                             per-lane density / speed / flow and a
                             per-CAV context dump.
"""

from __future__ import annotations

import os
import random
import socket
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# --- SUMO tool path discovery -----------------------------------------------
_SUMO_TOOL_CANDIDATES = [
    # Self-contained Eclipse SUMO framework (preferred on macOS)
    Path("/Library/Frameworks/EclipseSUMO.framework/Versions/1.22.0/EclipseSUMO/share/sumo/tools"),
    Path("/opt/homebrew/opt/sumo/share/sumo/tools"),
    Path("/usr/share/sumo/tools"),
    Path("/usr/local/share/sumo/tools"),
]
import os as _os
if _os.environ.get("SUMO_HOME"):
    _SUMO_TOOL_CANDIDATES.insert(0, Path(_os.environ["SUMO_HOME"]) / "tools")
for _p in _SUMO_TOOL_CANDIDATES:
    if _p.exists() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import traci  # type: ignore  # noqa: E402

# Preferred SUMO binary directory: framework's bin wins over broken brew copy.
_SUMO_BIN_CANDIDATES = [
    Path("/Library/Frameworks/EclipseSUMO.framework/Versions/1.22.0/EclipseSUMO/bin"),
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
]
if _os.environ.get("SUMO_HOME"):
    _SUMO_BIN_CANDIDATES.insert(0, Path(_os.environ["SUMO_HOME"]) / "bin")
SUMO_BIN_DIR: Path | None = None
for _p in _SUMO_BIN_CANDIDATES:
    if (_p / "sumo").exists():
        SUMO_BIN_DIR = _p
        break
if SUMO_BIN_DIR is None and shutil.which("sumo"):
    SUMO_BIN_DIR = Path(shutil.which("sumo")).parent
if SUMO_BIN_DIR is None:
    raise RuntimeError("Could not locate a working SUMO binary; install Eclipse SUMO "
                       "or set SUMO_HOME.")
SUMO_BIN = str(SUMO_BIN_DIR / "sumo")
NETCONVERT_BIN = str(SUMO_BIN_DIR / "netconvert")


# --- Geometry constants (paper §4.2) ----------------------------------------
NETWORK_NAME = "weaving_ramp"
UPSTREAM_LENGTH = 500.0
WEAVE_LENGTH = 420.0
DOWNSTREAM_LENGTH = 560.0
# All CAVs on main_in whose position < CONTROL_ZONE_END are "active"
# (can still execute lane-changing decisions in time). The remaining
# 100 m buffer lets an issued lane change complete (SUMO LC takes ~2 s
# at ~30 m/s ≈ 60 m) before the vehicle enters the weave zone.
CONTROL_ZONE_END = 400.0
STEP_LENGTH = 1.0
LANE_CAPACITY = 2200.0
FREE_FLOW_SPEED_KMH = 90.0

MAINLINE_EDGES = ("main_in", "weave", "main_out")
MAINLINE_LANES = 3
# Downstream main_out is narrowed to MAIN_OUT_LANES to create the
# weave-zone bottleneck: when the 3-lane weave has to funnel into
# MAIN_OUT_LANES downstream, merge conflicts accumulate in the weave.
MAIN_OUT_LANES = 2
ON_RAMP_EDGE = "on_in"
OFF_RAMP_EDGE = "off_out"


@dataclass
class RunConfig:
    """Specifies one simulation episode."""
    policy: str                 # "dama" | "dama_s" | "dama_c" | "dama_e0" | "maple" | "nlc" | "default" | "rule_periodic" | "rule_gap"
    penetration: float          # CAV fraction in main_through route
    demand_scale: float         # multiplier on base flow rates
    seed: int
    sim_end: int = 80           # total simulated time (s) — v43 §5.1
    flow_end: int = 80          # spawn flow continuously through the 80 s episode
    warmup: int = 15            # skip metrics before this time (s); aligned with one SA interval
    output_tag: str = ""        # suffix for tripinfo/summary paths
    extra: dict = field(default_factory=dict)  # scenario-specific (OOD, etc.)

    @property
    def tag(self) -> str:
        t = f"{self.policy}_p{int(self.penetration * 100)}_d{int(self.demand_scale * 100)}_s{self.seed}"
        return t if not self.output_tag else f"{t}_{self.output_tag}"


# --- Network generation -----------------------------------------------------

def build_network(sumo_dir: Path) -> Path:
    """Write .nod.xml/.edg.xml/.con.xml, run netconvert, return .net.xml."""
    sumo_dir.mkdir(parents=True, exist_ok=True)
    off_x = WEAVE_LENGTH + 140.0

    nodes = f"""<nodes>
    <node id="w0" x="{-UPSTREAM_LENGTH}" y="0.0" type="priority"/>
    <node id="m"  x="0.0" y="0.0" type="priority"/>
    <node id="d"  x="{WEAVE_LENGTH}" y="0.0" type="priority"/>
    <node id="e0" x="{WEAVE_LENGTH + DOWNSTREAM_LENGTH}" y="0.0" type="priority"/>
    <node id="r0" x="{-0.24 * UPSTREAM_LENGTH}" y="-200.0" type="priority"/>
    <node id="r1" x="{off_x}" y="-180.0" type="priority"/>
</nodes>
"""
    edges = f"""<edges>
    <edge id="main_in"  from="w0" to="m"  numLanes="{MAINLINE_LANES}" speed="30"/>
    <edge id="weave"    from="m"  to="d"  numLanes="{MAINLINE_LANES}" speed="25"/>
    <edge id="main_out" from="d"  to="e0" numLanes="{MAIN_OUT_LANES}" speed="30"/>
    <edge id="on_in"    from="r0" to="m"  numLanes="1" speed="20"/>
    <edge id="off_out"  from="d"  to="r1" numLanes="1" speed="18"/>
</edges>
"""
    # Downstream narrows: lanes 1 and 2 of weave both feed lane 1 of main_out
    # (lane 0 goes to off-ramp, lane 1 and 2 merge to main_out lane 1).
    # This is the "weave zone bottleneck" that makes DAMA's coordination matter.
    connections = """<connections>
    <connection from="main_in" to="weave" fromLane="0" toLane="0"/>
    <connection from="main_in" to="weave" fromLane="1" toLane="1"/>
    <connection from="main_in" to="weave" fromLane="2" toLane="2"/>
    <connection from="on_in"   to="weave" fromLane="0" toLane="0"/>
    <connection from="weave" to="main_out" fromLane="0" toLane="0"/>
    <connection from="weave" to="main_out" fromLane="1" toLane="1"/>
    <connection from="weave" to="main_out" fromLane="2" toLane="1"/>
    <connection from="weave" to="off_out"  fromLane="0" toLane="0"/>
</connections>
"""
    nod_path = sumo_dir / f"{NETWORK_NAME}.nod.xml"
    edg_path = sumo_dir / f"{NETWORK_NAME}.edg.xml"
    con_path = sumo_dir / f"{NETWORK_NAME}.con.xml"
    net_path = sumo_dir / f"{NETWORK_NAME}.net.xml"
    nod_path.write_text(nodes)
    edg_path.write_text(edges)
    con_path.write_text(connections)
    subprocess.run(
        [NETCONVERT_BIN,
         "--node-files", str(nod_path),
         "--edge-files", str(edg_path),
         "--connection-files", str(con_path),
         "--output-file", str(net_path)],
        check=True, capture_output=True, text=True,
    )
    return net_path


# --- Route / demand generation ----------------------------------------------

def generate_route_file(cfg: RunConfig, sumo_dir: Path) -> Path:
    """Write a .rou.xml for cfg using explicit <flow> elements keyed by
    veh/h. This avoids the Bernoulli-cap issue and exposes paper's
    Scenario demands (7200 – 18000 veh/h) directly."""
    sumo_dir.mkdir(parents=True, exist_ok=True)
    route_path = sumo_dir / f"routes_{cfg.tag}.rou.xml"
    rng = random.Random(cfg.seed)

    # Map demand_scale back to paper's veh/h aggregate; split across three
    # routes. Default split mainT 35%, mainE 31%, rampM 34% (matches MAPLE's
    # base proportions 0.52 : 0.46 : 0.50 normalized).
    total_veh_h = cfg.demand_scale * 5300.0
    shares = {"mainT": 0.52 / 1.48, "mainE": 0.46 / 1.48, "rampM": 0.50 / 1.48}
    flows_veh_h = {k: total_veh_h * s for k, s in shares.items()}

    # Heterogeneous-HDV scenario (S1): toggle via env var HDV_HETERO=1.
    # When enabled, HDV demand is split into aggressive (30%), hesitant
    # (30%), normal (40%) sub-types, each with distinct car-following
    # and lane-change parameters. This breaks SUMO's single-vType
    # assumption that the cooperative-LC model is tuned against.
    hdv_hetero = os.environ.get("HDV_HETERO", "").strip() == "1"

    # MiTra-calibrated continuous heterogeneity (B1): toggle via HDV_MITRA=1.
    # Replaces the single HDV vType with a 7-bucket vTypeDistribution
    # whose sigma values were chosen to reproduce the empirical speed_std
    # CDF observed in MiTra (Milan A50 drone trajectories). Buckets are
    # weighted to match the observed percentile shape:
    #   p10≈5 km/h  → sigma=0.40
    #   p25≈6 km/h  → sigma=0.55
    #   p50≈8 km/h  → sigma=0.85
    #   p75≈11 km/h → sigma=1.00
    #   p90≈15 km/h → sigma=1.20
    #   p95≈18 km/h → sigma=1.50
    # minGap covaries with sigma (aggressive drivers tighter gaps).
    # Per SUMO docs, vTypeDistribution samples at vehicle insertion.
    # HDV_MITRA takes precedence over HDV_HETERO when both set.
    hdv_mitra = os.environ.get("HDV_MITRA", "").strip() == "1"

    # Adversarial HDV stress test: a fraction of HDV traffic is replaced
    # by `hdv_adv` — a vType with extreme parameters modelling panicky /
    # reckless human drivers (high lcAssertive, lcImpatience, sigma; near-
    # zero minGap; ignore lane discipline). This stresses the well-tuned
    # SUMO LC heuristic, which assumes neighbours behave within a normal
    # parameter range. The §3 DAMA framework's CA is hypothesised to
    # identify these adversarial neighbours via χ_i records (sustained
    # high decision_margin + low feasibility) and apply E_k masking to
    # mitigate cascade. Toggle via HDV_ADVERSARIAL_FRAC ∈ [0, 1]; 0 = off.
    try:
        hdv_adv_frac = float(os.environ.get("HDV_ADVERSARIAL_FRAC", "0"))
    except (TypeError, ValueError):
        hdv_adv_frac = 0.0
    hdv_adv_frac = max(0.0, min(1.0, hdv_adv_frac))

    if hdv_mitra:
        # MiTra-calibrated 7-bucket sigma distribution. Each bucket is a
        # standalone vType referenced by a vTypeDistribution; SUMO picks
        # one at vehicle insertion. minGap and lcAssertive covary with
        # sigma so aggressive drivers (high sigma) take tighter gaps.
        # Bucket weights are normalised cumulative-CDF deltas of MiTra's
        # speed_std distribution (p10/p25/p40/p55/p70/p85/p95 anchors).
        # SUMO constraint: sigma ∈ [0, 1]. To reproduce MiTra's p95
        # speed_std (~18 km/h) which exceeds what sigma=1.0 alone yields
        # (~9-10 km/h), the upper buckets also amplify lcAssertive,
        # lcSpeedGain, and shrink minGap so that aggressive drivers
        # produce more lane-change-driven speed variation. Thus the
        # 7-bucket distribution combines (sigma, minGap, lcAssertive,
        # lcSpeedGain, maxSpeed) covariates that *jointly* match the
        # MiTra speed_std distribution.
        mitra_buckets = [
            # (sigma, minGap, lcAssertive, lcSpeedGain, maxSpeed, weight)
            (0.40, 4.5, 0.4, 0.3, 27, 0.10),  # ≈ p10 (5 km/h speed_std)
            (0.55, 3.5, 0.6, 0.5, 28, 0.15),  # ≈ p25 (6.4)
            (0.70, 3.0, 0.8, 0.8, 29, 0.15),  # ≈ p40 (7.6)
            (0.85, 2.5, 1.0, 1.0, 30, 0.20),  # ≈ p55 (9.0)
            (0.95, 2.0, 1.5, 1.4, 31, 0.15),  # ≈ p70 (11.0)
            (1.00, 1.7, 2.0, 1.8, 32, 0.15),  # ≈ p85 (14.5)
            (1.00, 1.3, 2.5, 2.2, 33, 0.10),  # ≈ p95 (17.5)
        ]
        # SUMO syntax: <vTypeDistribution id="..."><vType .../></vTypeDistribution>
        # with sub-vTypes defined INLINE (each carries its own params and a
        # `probability` attribute). Sub-vTypes are NOT visible outside the
        # distribution; flows reference the distribution id.
        vtypes = ['    <vTypeDistribution id="hdv">']
        for i, (sig, mg, asrt, sg, vmax, w) in enumerate(mitra_buckets):
            vtypes.append(
                f'      <vType id="hdv_m{i}" probability="{w}" '
                f'accel="2.0" decel="4.5" sigma="{sig}" length="5" '
                f'minGap="{mg}" maxSpeed="{vmax}" '
                f'lcStrategic="1.0" lcCooperative="0.0" '
                f'lcAssertive="{asrt}" lcSpeedGain="{sg}" '
                f'color="0,{50 + 25*i},{200 - 20*i}"/>'
            )
        vtypes.append('    </vTypeDistribution>')
    elif hdv_hetero:
        vtypes = [
            # Aggressive: tight gap, quick LC, eager speed-gain
            '    <vType id="hdv_agg" accel="2.5" decel="5.5" sigma="0.9" '
            'length="5" minGap="1.5" maxSpeed="33" lcStrategic="1.0" '
            'lcCooperative="0.0" lcAssertive="2.5" lcSpeedGain="2.0" '
            'color="0,128,255"/>',
            # Hesitant: large gap, slow start, rarely LC for speed
            '    <vType id="hdv_hes" accel="1.5" decel="4.0" sigma="0.4" '
            'length="5" minGap="4.0" maxSpeed="27" lcStrategic="0.5" '
            'lcCooperative="0.0" lcAssertive="0.5" lcSpeedGain="0.3" '
            'color="0,64,128"/>',
            # Normal: current baseline params
            '    <vType id="hdv_nrm" accel="2.0" decel="4.5" sigma="0.6" '
            'length="5" minGap="2.5" maxSpeed="30" lcStrategic="1.0" '
            'lcCooperative="0.0" color="0,0,255"/>',
        ]
    else:
        vtypes = [
            # Single HDV vType (default): humans plan ahead (lcStrategic=1.0)
            # but do NOT cooperatively yield (lcCooperative=0.0).
            '    <vType id="hdv" accel="2.0" decel="4.5" sigma="0.6" length="5" minGap="2.5" maxSpeed="30" lcStrategic="1.0" lcCooperative="0.0" color="0,0,255"/>',
        ]

    # Adversarial HDV vType: extreme parameters modelling panicky drivers.
    # Only emitted when HDV_ADVERSARIAL_FRAC > 0.
    adv_vtype = (
        '    <vType id="hdv_adv" accel="3.5" decel="6.0" sigma="1.0" '
        'length="5" minGap="0.8" maxSpeed="40" '
        'lcStrategic="0.3" lcCooperative="0.0" '
        'lcAssertive="3.0" lcSpeedGain="3.0" lcImpatience="1.0" '
        'lcKeepRight="0.0" color="255,128,0"/>'
    )

    header = [
        '<routes>',
        *vtypes,
        *( [adv_vtype] if hdv_adv_frac > 0 else [] ),
        '    <vType id="cav" accel="2.6" decel="4.8" sigma="0.2" length="5" minGap="1.6" maxSpeed="30" lcStrategic="0.6" lcCooperative="0.9" color="255,0,0"/>',
        '    <route id="main_through" edges="main_in weave main_out"/>',
        '    <route id="main_exit"    edges="main_in weave off_out"/>',
        '    <route id="ramp_to_main" edges="on_in weave main_out"/>',
    ]

    # Emit <flow> elements per route, tagging mainT with a CAV fraction.
    body: list[str] = []
    flow_end = cfg.flow_end
    # For main_through, split into separate CAV and HDV flows to control
    # the penetration exactly (SUMO's flow does not have a per-class ratio
    # knob; two parallel flows work).
    mt_veh_h = flows_veh_h["mainT"]
    cav_veh_h = mt_veh_h * cfg.penetration
    hdv_veh_h = mt_veh_h * (1.0 - cfg.penetration)
    body.append(
        f'    <flow id="mainT_cav" type="cav" route="main_through" '
        f'begin="0" end="{flow_end}" vehsPerHour="{cav_veh_h:.1f}" '
        f'departLane="best" departSpeed="max"/>'
    )
    if hdv_hetero:
        # Split each HDV flow 30/30/40 across {agg, hes, nrm} sub-types.
        for route_id, route_name, base_h, dep_lane in (
            ("mainT_hdv", "main_through", hdv_veh_h, "best"),
            ("mainE_hdv", "main_exit", flows_veh_h["mainE"], "0"),
            ("rampM_hdv", "ramp_to_main", flows_veh_h["rampM"], "0"),
        ):
            for share, sub in ((0.30, "agg"), (0.30, "hes"), (0.40, "nrm")):
                body.append(
                    f'    <flow id="{route_id}_{sub}" type="hdv_{sub}" '
                    f'route="{route_name}" '
                    f'begin="0" end="{flow_end}" '
                    f'vehsPerHour="{base_h * share:.1f}" '
                    f'departLane="{dep_lane}" departSpeed="max"/>'
                )
    else:
        # If HDV_ADVERSARIAL_FRAC > 0, split each HDV flow into normal +
        # adversarial portions. The normal portion uses the regular `hdv`
        # vType (single or vTypeDistribution depending on hdv_mitra). The
        # adversarial portion uses `hdv_adv` with extreme params.
        adv = hdv_adv_frac
        nrm = 1.0 - adv
        for fid, route_name, base_h, dep_lane in (
            ("mainT_hdv", "main_through", hdv_veh_h, "best"),
            ("mainE_hdv", "main_exit", flows_veh_h["mainE"], "0"),
            ("rampM_hdv", "ramp_to_main", flows_veh_h["rampM"], "0"),
        ):
            body.append(
                f'    <flow id="{fid}" type="hdv" route="{route_name}" '
                f'begin="0" end="{flow_end}" '
                f'vehsPerHour="{base_h * nrm:.1f}" '
                f'departLane="{dep_lane}" departSpeed="max"/>'
            )
            if adv > 0:
                body.append(
                    f'    <flow id="{fid}_adv" type="hdv_adv" route="{route_name}" '
                    f'begin="0" end="{flow_end}" '
                    f'vehsPerHour="{base_h * adv:.1f}" '
                    f'departLane="{dep_lane}" departSpeed="max"/>'
                )
    route_path.write_text("\n".join(header + body + ["</routes>"]) + "\n")
    return route_path


def generate_sumocfg(cfg: RunConfig, net_path: Path, route_path: Path,
                     configs_dir: Path, results_dir: Path) -> tuple[Path, Path, Path]:
    configs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    # Always write absolute paths inside sumocfg so SUMO resolves correctly
    # regardless of the caller's cwd.
    net_path = Path(net_path).resolve()
    route_path = Path(route_path).resolve()
    tripinfo_path = (results_dir / f"tripinfo_{cfg.tag}.xml").resolve()
    summary_path = (results_dir / f"summary_{cfg.tag}.xml").resolve()
    cfg_path = (configs_dir / f"{cfg.tag}.sumocfg").resolve()
    content = f"""<configuration>
    <input>
        <net-file value="{net_path}"/>
        <route-files value="{route_path}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{cfg.sim_end}"/>
        <step-length value="{STEP_LENGTH}"/>
    </time>
    <processing>
        <time-to-teleport value="120"/>
        <lanechange.duration value="2"/>
    </processing>
    <report>
        <verbose value="false"/>
        <duration-log.disable value="true"/>
        <no-step-log value="true"/>
    </report>
    <output>
        <tripinfo-output value="{tripinfo_path}"/>
        <summary-output value="{summary_path}"/>
    </output>
</configuration>
"""
    cfg_path.write_text(content)
    return cfg_path, tripinfo_path, summary_path


# --- TraCI session ----------------------------------------------------------

def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        return int(s.getsockname()[1])


class SumoSession:
    """Thin wrapper around a TraCI connection with common state helpers."""

    def __init__(self, cfg: RunConfig, cfg_path: Path):
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.proc: subprocess.Popen | None = None
        self.conn = None
        self._current_t = 0.0

    def __enter__(self):
        port = _get_free_port()
        self.proc = subprocess.Popen(
            [SUMO_BIN, "-c", str(self.cfg_path),
             "--seed", str(self.cfg.seed),
             "--remote-port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            try:
                self.conn = traci.connect(port=port, numRetries=0)
                break
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"SUMO exited early. Check {SUMO_BIN} and {self.cfg_path}")
                time.sleep(0.2)
        if self.conn is None:
            if self.proc is not None:
                self.proc.kill()
            raise RuntimeError(f"Failed to connect to SUMO on port {port}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()

    # --- step / time ------------------------------------------------------
    def step(self) -> float:
        self.conn.simulationStep()
        self._current_t = self.conn.simulation.getTime()
        return self._current_t

    @property
    def time(self) -> float:
        return self._current_t

    # --- per-lane state (edge = main_in / weave / main_out) --------------
    def lane_state(self, edge_id: str, lane_count: int = MAINLINE_LANES):
        """Return (density[veh/m], speed[km/h], flow[veh/s]) per lane."""
        dens, spd, flow = [], [], []
        for idx in range(lane_count):
            lid = f"{edge_id}_{idx}"
            length_m = max(self.conn.lane.getLength(lid), 1e-6)
            speed_ms = self.conn.lane.getLastStepMeanSpeed(lid)
            speed_kmh = speed_ms * 3.6
            density_veh_m = self.conn.lane.getLastStepVehicleNumber(lid) / length_m
            q_veh_s = density_veh_m * max(speed_ms, 0.5)  # veh/s
            dens.append(density_veh_m)
            spd.append(speed_kmh)
            flow.append(q_veh_s)
        return dens, spd, flow

    def lane_speed_std(self, edge_id: str, lane_idx: int) -> float:
        lid = f"{edge_id}_{lane_idx}"
        ids = self.conn.lane.getLastStepVehicleIDs(lid)
        if len(ids) < 2:
            return 0.0
        speeds = [self.conn.vehicle.getSpeed(v) * 3.6 for v in ids]
        mean = sum(speeds) / len(speeds)
        var = sum((s - mean) ** 2 for s in speeds) / len(speeds)
        return var ** 0.5

    # --- upstream/downstream boundary flows ------------------------------
    def mainline_inflow(self, edge_id: str = "main_in"):
        _, _, q = self.lane_state(edge_id)
        return q

    def on_ramp_flow_per_main_lane(self):
        """Return (per-main-lane veh/s contribution from on-ramp, total veh/s)."""
        _, _, q = self.lane_state(ON_RAMP_EDGE, lane_count=1)
        q_ramp = q[0]  # veh/s
        distributed = [0.0] * MAINLINE_LANES
        distributed[0] = q_ramp  # on-ramp merges into lane 0
        return distributed, q_ramp

    # --- CAV tracking ----------------------------------------------------
    def list_cavs_in_u_region(self) -> list[str]:
        """Return CAV IDs currently in the upstream U region (main_in, pos<CONTROL_ZONE_END)."""
        out = []
        for vid in self.conn.vehicle.getIDList():
            if self.conn.vehicle.getTypeID(vid) != "cav":
                continue
            if self.conn.vehicle.getRoadID(vid) != "main_in":
                continue
            if self.conn.vehicle.getLanePosition(vid) > CONTROL_ZONE_END:
                continue
            if self.conn.vehicle.getRouteID(vid) != "main_through":
                continue
            out.append(vid)
        return out

    def cav_context(self, vid: str, window_m: float = 50.0) -> dict | None:
        """Per-CAV context for CA input: lane, position, speed, local
        neighbourhood. The ±window_m ("W") window is longitudinal along
        the path and **spans the main_in → weave edge boundary**: when a
        CAV near the end of main_in looks forward, the window
        transparently extends into the first (W − remaining_main_in)
        metres of the weave edge, so vehicles on the weave edge count
        toward density / forward_gap / local speed. This matches paper
        §3.3.1's "±W-metre window" semantics."""
        if vid not in self.conn.vehicle.getIDList():
            return None
        lane = self.conn.vehicle.getLaneIndex(vid)
        pos = self.conn.vehicle.getLanePosition(vid)
        speed = self.conn.vehicle.getSpeed(vid) * 3.6

        main_in_len = self.conn.lane.getLength("main_in_0")  # all mainline lanes same length
        remaining_on_main_in = max(0.0, main_in_len - pos)

        neigh = {}
        for dl in (-1, 0, +1):
            tl = lane + dl
            if tl < 0 or tl >= MAINLINE_LANES:
                neigh[dl] = None
                continue

            # Collect vehicles within ±window_m longitudinally, spanning
            # main_in and (optionally) the first part of weave.
            collected = []  # list of (path_gap_signed, speed_ms)
            main_in_lid = f"main_in_{tl}"
            for v in self.conn.lane.getLastStepVehicleIDs(main_in_lid):
                if v == vid:
                    continue
                v_pos = self.conn.vehicle.getLanePosition(v)
                path_signed = v_pos - pos  # negative = behind
                if abs(path_signed) <= window_m:
                    collected.append((path_signed, self.conn.vehicle.getSpeed(v)))

            # If window extends past main_in end, sample weave lane.
            if window_m > remaining_on_main_in:
                weave_lid = f"weave_{tl}"
                weave_budget = window_m - remaining_on_main_in  # how far into weave
                for v in self.conn.lane.getLastStepVehicleIDs(weave_lid):
                    v_pos = self.conn.vehicle.getLanePosition(v)
                    if v_pos <= weave_budget:
                        # Path gap from CAV (positive, ahead of CAV).
                        path_signed = remaining_on_main_in + v_pos
                        collected.append((path_signed, self.conn.vehicle.getSpeed(v)))

            # Aggregate
            if not collected:
                # Fall back to lane-wide mean speed, report no forward_gap.
                fallback_speed = self.conn.lane.getLastStepMeanSpeed(main_in_lid) * 3.6
                mean_speed = fallback_speed
                density = 0.0  # effectively empty window
                fwd_gap = 200.0
            else:
                mean_speed = sum(s for _, s in collected) * 3.6 / len(collected)
                # Window length is 2W (both sides). Density = count / length (veh/km).
                density = len(collected) / (2 * window_m / 1000.0)
                leads = [gap for gap, _ in collected if gap > 0]
                fwd_gap = min(leads) if leads else 200.0

            neigh[dl] = {
                "mean_speed_loc": round(mean_speed, 1),
                "density_loc": round(density, 1),
                "forward_gap": round(fwd_gap, 1),
            }
        return {
            "id": vid,
            "lane": lane,
            "position_x": round(pos, 1),
            "speed_kmh": round(speed, 1),
            "neighbourhood": neigh,
        }

    # --- action masking --------------------------------------------------
    def force_stay(self, vid: str) -> None:
        """Disable SUMO's lane-change logic for vid this step (E_k action mask)."""
        if vid in self.conn.vehicle.getIDList():
            self.conn.vehicle.setLaneChangeMode(vid, 0)

    def release_stay(self, vid: str) -> None:
        """Restore SUMO's default lane-change mode (bitmask 1621)."""
        if vid in self.conn.vehicle.getIDList():
            self.conn.vehicle.setLaneChangeMode(vid, 1621)


# --- Output parsing ---------------------------------------------------------

def parse_tripinfo(path: Path) -> dict:
    tree = ET.parse(path)
    durations, time_losses, route_lengths = [], [], []
    for t in tree.getroot().findall("tripinfo"):
        durations.append(float(t.attrib["duration"]))
        time_losses.append(float(t.attrib["timeLoss"]))
        route_lengths.append(float(t.attrib["routeLength"]))
    n = len(durations)
    return {
        "arrived": n,
        "avg_duration": sum(durations) / n if n else float("nan"),
        "avg_time_loss": sum(time_losses) / n if n else float("nan"),
        "avg_route_length": sum(route_lengths) / n if n else float("nan"),
    }


def parse_summary(path: Path) -> dict:
    tree = ET.parse(path)
    running, halting, ended = [], [], []
    for step in tree.getroot().findall("step"):
        running.append(float(step.attrib.get("running", 0)))
        halting.append(float(step.attrib.get("halting", 0)))
        ended.append(float(step.attrib.get("ended", 0)))
    return {
        "avg_running": (sum(running) / len(running)) if running else float("nan"),
        "avg_halting": (sum(halting) / len(halting)) if halting else float("nan"),
        "ended_total": max(ended) if ended else 0.0,
    }
