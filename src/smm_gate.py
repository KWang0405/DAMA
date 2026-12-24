"""
Deterministic agreement gate (v43 §3.6).

Used in two places:
  * `dama_det` policy — runs as the CA replacement when no LLM is
    available. Same input/output contract as the LLM CA so dama_runtime
    can branch by policy name.
  * Fallback inside the LLM CA client — when the LLM call fails or
    its output violates the schema, we fall back to (∅, ∅, ∅) per the
    paper, but the deterministic gate's verdict is also logged for
    diagnostic comparison.

The gate reads SA's macro-state and each CAV's full intent record
χ_i = (spatial fields + intent: desired_action, target_lane,
decision_margin, feasible, self_confidence) and returns one of four
buckets per agent: priority | negotiation | veto | noop. Aggregating
over agents yields (E_k, P_k, N_k); the κ_E cap is applied at the end.

Decision skeleton (paper §3.6, four-quadrant table):

  System value          Self value      → bucket
  --------------------------------------+----------
  POSITIVE_HIGH         HIGH            → P_k (priority)
  POSITIVE_HIGH         LOW             → N_k (negotiation)
  NEGATIVE              HIGH            → E_k (veto)        [LC only]
  NEGATIVE              LOW             → no-op
  POSITIVE_LOW / 0      any             → no-op

NB. v43 system value is evaluated relative to the *team-preferred
action* for this CAV's position (e.g. "LC out of the bn lane" under
down_rec). If the agent's intent matches that direction and is
feasible, we read self HIGH; otherwise self LOW → N_k. This matches
the paper's framing: N_k is "system favours action but agent is
reluctant".
"""

from __future__ import annotations

from dataclasses import dataclass

# Hyperparameters (paper §5.1)
KAPPA_E = 0.20
SELF_HIGH_THRESHOLD = 0.6

# System-value thresholds
SYS_POSITIVE_HIGH = 0.65
SYS_NEGATIVE = -0.5

# Density / gap thresholds borrowed from existing CA prompt (Case A/C)
JAM_DENSITY = 60.0
JAM_GAP = 15.0
FREE_FLOW_LOC_KMH = 50.0


def _regime_from_zeta2(z2: float) -> str:
    if z2 > 0.6:
        return "up_prev"
    if z2 < 0.4:
        return "down_rec"
    return "bal"


def build_smm(y_sa: dict) -> dict:
    """Extend SA's y_k into a structured shared mental model usable by
    the gate. v49: lane_role lookup keyed by lane index."""
    stage = y_sa.get("legacy_stage", "stable")
    bn = list(y_sa.get("bottleneck_lanes", []))
    z2 = float(y_sa.get("recommended_zeta2", 0.5))
    regime = _regime_from_zeta2(z2)

    if regime == "down_rec":
        team_goal = "vacate bottleneck-lane capacity"
    elif regime == "up_prev":
        team_goal = "spread upstream pressure into non-bn lanes"
    else:
        team_goal = "moderate cooperation; intervene only on clear cases"

    # v49: build a lane->role lookup. If per_lane_state is missing (old
    # callers, fallback path), synthesise from bottleneck_lanes so
    # downstream code always sees a populated map.
    lane_role: dict[int, str] = {}
    per_lane = y_sa.get("per_lane_state") or []
    for entry in per_lane:
        try:
            lane_role[int(entry["lane"])] = str(entry.get("role", "neutral"))
        except (KeyError, TypeError, ValueError):
            continue
    if not lane_role:
        # Fallback derivation: bottleneck lanes -> block_entry, others
        # -> absorb if regime up_prev/bal else neutral.
        for lane in bn:
            lane_role[int(lane)] = "block_entry"

    return {
        "regime": regime,
        "stage": stage,
        "bottleneck_lanes": bn,
        "zeta2": z2,
        "team_goal": team_goal,
        "lane_role": lane_role,
    }


def _role_of(smm: dict, lane: int | None) -> str:
    if lane is None:
        return "neutral"
    return smm.get("lane_role", {}).get(int(lane), "neutral")


def _neigh(chi: dict, dl: int) -> dict | None:
    n = chi.get("neighbourhood", {})
    return n.get(dl) if dl in n else n.get(str(dl))


def _intent_targets_jam(chi: dict) -> bool:
    """Is the CAV's desired LC heading into a saturated lane?
    Case A/C of the paper exclusion rules (§8.2)."""
    intent = chi.get("intent", {})
    desired = intent.get("desired_action", "stay")
    if desired == "stay":
        return False
    target = intent.get("target_lane")
    if target is None or target == chi.get("lane"):
        return False
    dl = target - chi.get("lane", 0)
    if dl not in (-1, +1):
        return False
    adj = _neigh(chi, dl)
    if not adj:
        # Missing neighbour → can't claim it's a jam; treat as not-harm.
        return False
    return (adj.get("density_loc", 0.0) > JAM_DENSITY
            and adj.get("forward_gap", 999.0) < JAM_GAP)


def _intent_targets_bn(chi: dict, bn: list[int]) -> bool:
    intent = chi.get("intent", {})
    desired = intent.get("desired_action", "stay")
    if desired == "stay":
        return False
    return intent.get("target_lane") in bn


def _intent_targets_block_entry(chi: dict, smm: dict) -> bool:
    """v49: CASE D core check -- target lane has role=block_entry."""
    intent = chi.get("intent", {})
    if intent.get("desired_action", "stay") == "stay":
        return False
    return _role_of(smm, intent.get("target_lane")) == "block_entry"


def _intent_targets_absorb(chi: dict, smm: dict) -> bool:
    """v49: target lane has role=absorb (productive sink)."""
    intent = chi.get("intent", {})
    if intent.get("desired_action", "stay") == "stay":
        return False
    return _role_of(smm, intent.get("target_lane")) == "absorb"


def system_value(chi: dict, smm: dict) -> float:
    """Team-preference value for the action *the system wants* this CAV
    to take, given its position. Returns ∈ [-1, +1].

    v49: per-lane role overrides bn-list inference where the role is
    available. block_entry target -> -1.0 (harmful). evacuate own +
    absorb target -> high positive (regime-aligned). absorb target
    only -> moderate positive. congested_recovering / neutral -> low
    or zero.

    Negative ⇒ the CAV's intent is actively harmful.
    Positive ⇒ the CAV is in a position where the team wants a
    cooperative action; magnitude reflects leverage.
    """
    bn = smm.get("bottleneck_lanes", [])
    own = chi.get("lane", 0)
    pos_x = chi.get("position_x", 0.0)
    regime = smm.get("regime", "bal")
    own_role = _role_of(smm, own)

    # Harmful intent: target is block_entry (v49) OR legacy bn-merge
    # OR jam-merge by local-density check.
    if _intent_targets_block_entry(chi, smm):
        return -1.0
    if _intent_targets_bn(chi, bn) or _intent_targets_jam(chi):
        return -1.0

    target_absorb = _intent_targets_absorb(chi, smm)

    # Role-conditioned positive scoring.
    if regime == "down_rec":
        # Want CAVs to leave evacuate lanes into absorb lanes.
        if own_role == "evacuate" and target_absorb:
            return 1.0
        if own_role == "evacuate":
            return 0.7
        if own in bn:
            return 0.8           # legacy fallback
        return 0.2
    if regime == "up_prev":
        # Want upstream CAVs to move into absorb lanes early.
        if target_absorb and pos_x < 100.0:
            return 0.9
        if target_absorb:
            return 0.7
        if own in bn:
            return 0.5
        return 0.7 if pos_x < 100.0 else 0.4
    # bal
    if target_absorb:
        return 0.7
    if own in bn:
        return 0.6
    return 0.3


def _self_high(chi: dict) -> bool:
    """Is the CAV confident about a system-aligned cooperative move?

    HIGH if the agent's desired action is a feasible LC and confidence
    ≥ threshold. A confident `stay` does NOT count as self HIGH for the
    cooperative-action axis: the team-preferred action is the LC, and
    a stay-intent agent is "reluctant" by definition of N_k.
    """
    intent = chi.get("intent", {})
    desired = intent.get("desired_action", "stay")
    feasible = intent.get("feasible", False)
    conf = intent.get("self_confidence", 0.0)
    if desired == "stay":
        return False
    return feasible and conf >= SELF_HIGH_THRESHOLD


def _intent_high_confidence(chi: dict) -> bool:
    """Confidence in the agent's *own* intent (used for E_k: only veto a
    confidently-going-to-act CAV — confidently-staying CAVs go to no-op
    or N_k, not E_k)."""
    intent = chi.get("intent", {})
    return intent.get("self_confidence", 0.0) >= SELF_HIGH_THRESHOLD


@dataclass
class GateRow:
    id: str
    bucket: str            # priority | negotiation | veto | noop
    sys_val: float
    self_high: bool
    reason: str


def gate_decision(chi: dict, smm: dict) -> GateRow:
    """Per-CAV four-quadrant agreement gate."""
    sv = system_value(chi, smm)
    sh = _self_high(chi)
    desired = chi.get("intent", {}).get("desired_action", "stay")

    # E_k: NEGATIVE system value AND confident *about that harmful action*.
    # Only mask non-stay intents — staying is always available.
    if sv <= SYS_NEGATIVE and desired in ("left", "right") and _intent_high_confidence(chi):
        return GateRow(
            id=chi["id"], bucket="veto",
            sys_val=sv, self_high=sh,
            reason=f"intent={desired}->jam/bn under {smm['regime']}",
        )

    # P_k: POSITIVE_HIGH system value AND self HIGH.
    if sv >= SYS_POSITIVE_HIGH and sh:
        return GateRow(
            id=chi["id"], bucket="priority",
            sys_val=sv, self_high=sh,
            reason=f"sys+self aligned under {smm['regime']}",
        )

    # N_k: POSITIVE_HIGH system value but self LOW (reluctant).
    if sv >= SYS_POSITIVE_HIGH and not sh:
        return GateRow(
            id=chi["id"], bucket="negotiation",
            sys_val=sv, self_high=sh,
            reason=f"sys high but self low ({desired}) under {smm['regime']}",
        )

    return GateRow(
        id=chi["id"], bucket="noop",
        sys_val=sv, self_high=sh,
        reason="ambiguous; left to controller",
    )


def aggregate_schedule(rows: list[GateRow], n_active: int,
                        kappa_e: float = KAPPA_E) -> tuple[list[str], list[str], list[str]]:
    """Build (excluded, priority_set, negotiation_set) from per-CAV gate
    decisions; apply the |E_k| ≤ κ_E |I^U_k| cap."""
    veto = [r for r in rows if r.bucket == "veto"]
    priority = [r.id for r in rows if r.bucket == "priority"]
    negotiation = [r.id for r in rows if r.bucket == "negotiation"]
    # Order veto by descending |sys_val| (most clearly negative first).
    veto.sort(key=lambda r: r.sys_val)  # ascending → most negative first
    cap = max(0, int(kappa_e * max(n_active, 0)))
    excluded = [r.id for r in veto[:cap]]
    return excluded, priority, negotiation


def call_ca_det(y_sa: dict, cavs: list[dict],
                ca_hist: list[dict] | None = None) -> dict:
    """Deterministic CA used by the `dama_det` policy.

    Same return shape as ca_client.call_ca:
        {reasoning, regime, excluded, priority_set, negotiation_set, fallback}
    """
    smm = build_smm(y_sa)
    if not cavs:
        return {
            "reasoning": "no active CAVs (det gate)",
            "regime": smm["regime"],
            "excluded": [],
            "priority_set": [],
            "negotiation_set": [],
            "fallback": False,
        }
    rows = [gate_decision(chi, smm) for chi in cavs]
    excluded, priority, negotiation = aggregate_schedule(rows, n_active=len(cavs))
    n_v = sum(r.bucket == "veto" for r in rows)
    n_p = sum(r.bucket == "priority" for r in rows)
    n_n = sum(r.bucket == "negotiation" for r in rows)
    role_str = ",".join(f"{l}:{r}" for l, r in sorted(smm.get("lane_role", {}).items()))
    reasoning = (
        f"det-gate v49: regime={smm['regime']} stage={smm['stage']} "
        f"bn={smm['bottleneck_lanes']} roles=[{role_str}] -> "
        f"|E|={len(excluded)}/{n_v} (post-cap), "
        f"|P|={n_p}, |N|={n_n}."
    )
    return {
        "reasoning": reasoning,
        "regime": smm["regime"],
        "excluded": excluded,
        "priority_set": priority,
        "negotiation_set": negotiation,
        "fallback": False,
    }
