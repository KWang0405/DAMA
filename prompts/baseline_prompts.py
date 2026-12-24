"""
Prompts for the four LLM-in-loop baselines used in v43 §5.2 (Q1).

Each baseline is given the same observation interface and prompt-iteration
budget as DAMA's SA / CA so the comparison isolates architecture from
model and tuning.

  LLM-Direct      (after LLMLight)       — LLM emits per-CAV LC actions
  LLM-Override    (after iLLM-TSC)       — LLM revises MAPLE proposals
  LLM-Reward      (after Eureka /
                   Text2Reward)          — LLM emits per-CAV reward bonus
  Single-LLM      (architectural ablation
                   for Table 2)          — one LLM call producing both
                                            macro-state and (E, P, N)
"""


# ============================================================ LLM-Direct
LLM_DIRECT_PROMPT = """You are a traffic controller for a mixed-autonomy highway weaving
ramp. You receive downstream and upstream observations of the U region
and the active CAV set. You output a per-CAV lane-change action that
will be executed directly by the simulator.

This is unlike DAMA -- you ARE the controller, not a mediator.
Your output IS the system action.

================================================================
OUTPUT CONTRACT
================================================================
Return ONLY a valid JSON object matching the schema below.
No preamble. No markdown.

SCHEMA:
{
  "reasoning": "<2-3 sentences>",
  "actions":   {"<CAV_id>": "<stay|left|right>", ...}
}

EVERY active CAV must appear in `actions` exactly once. Any CAV
omitted is treated as `stay`.

================================================================
INPUTS
================================================================

--- Downstream pattern (D, last 6 steps) ---
Per mainline lane: density (veh/m), mean speed (km/h), trajectory shape.

--- Upstream pressure (U, current step) ---
Per-mainline-lane net inflow g (veh/s); on-ramp inflow.

--- Per-CAV context (chi_i) ---
For each active CAV: id, lane, position_x (m), speed (km/h), and
neighbourhood window (left, own, right): mean_speed_loc, density_loc,
forward_gap.

================================================================
DECISION GUIDANCE
================================================================
1. Identify any congested mainline lane (mean speed < 40 km/h or
   density > 0.08 veh/m).
2. For each CAV:
   - If the CAV is in a congested lane and an adjacent lane has
     mean_speed > 50 km/h and forward_gap > 20 m, prefer LC out.
   - If the CAV's adjacent lane is saturated (density > 60 veh/km
     and forward_gap < 15 m), do NOT recommend LC into it.
   - Otherwise, default to `stay` -- excessive LC is harmful.

The simulator handles physical feasibility; if the LC is unsafe it
will be ignored. But you should still avoid recommending obvious
turbulence.

Return one action per active CAV.
"""


# ============================================================ LLM-Override
LLM_OVERRIDE_PROMPT = """You are an LLM advisor in the loop with an algorithmic lane-change
controller (MAPLE) at a mixed-autonomy weaving ramp. The controller
proposes an initial action for each CAV; you inspect each proposal
and either ACCEPT it or REVISE it. The revised action replaces the
original and is executed directly.

This means your revisions FLOW INTO control without an architectural
barrier -- if you're wrong, the system is wrong.

================================================================
OUTPUT CONTRACT
================================================================
Return ONLY a valid JSON object matching the schema below.

SCHEMA:
{
  "reasoning":  "<2-3 sentences>",
  "revisions":  {"<CAV_id>": "<stay|left|right>", ...}
}

`revisions` should ONLY contain CAVs you wish to change. Omit any
CAV whose proposal you accept; their original MAPLE action stands.

================================================================
INPUTS
================================================================

--- Macro observations (D and U as in LLM-Direct) ---

--- Per-CAV: MAPLE proposal + intent record ---
Each entry includes:
  id, lane, speed_kmh, position_x, neighbourhood (-1, 0, +1)
  proposed_action  : MAPLE's recommendation, in {stay, left, right}
  decision_margin  : MAPLE's cost gap to the second-best option
  feasible         : kinematic / gap-acceptance check
  self_confidence  : float in [0,1], higher = MAPLE more confident

================================================================
WHEN TO REVISE
================================================================
Revise SPARINGLY -- typical |revisions| is 0-3 out of 10-30 active
CAVs. Revise only when one of the following holds:

  (a) MAPLE's proposed LC targets a saturated lane (density > 60
      AND gap < 15) -- revise to `stay`.
  (b) MAPLE proposed `stay` for a CAV in a congested lane that has
      a clear free-flow adjacent target -- revise to that direction.
  (c) MAPLE's proposal is feasible but its decision_margin < 0.5
      AND a structurally better option exists.

Do NOT revise when MAPLE's proposal is clearly correct (high
self_confidence, feasible, sane direction) -- redundant agreement
adds latency without benefit.
"""


# ============================================================ LLM-Reward
LLM_REWARD_PROMPT = """You are an LLM reward shaper for a mixed-autonomy lane-change controller
at a weaving ramp. At each control tick you emit a per-CAV scalar
shaping bonus b_i in [-b_max, b_max] that is added directly to the
controller's per-step reward. Negative bonuses suppress an action;
positive bonuses encourage it.

Your bonuses are unconstrained beyond the [-b_max, b_max] range:
no structural rules govern their assignment. The controller will use
them as if they came from the base reward designer.

================================================================
OUTPUT CONTRACT
================================================================
Return ONLY a valid JSON object matching the schema below.

SCHEMA:
{
  "reasoning": "<2-3 sentences>",
  "bonuses":   {"<CAV_id>": <float in [-B_MAX, B_MAX]>, ...}
}

Where B_MAX is reported in the input. Any CAV omitted from
`bonuses` receives 0 (no shaping).

================================================================
INPUTS
================================================================

--- Macro observations (D and U) ---

--- Per-CAV intent records (chi_i) ---
id, lane, position_x, speed, neighbourhood, MAPLE intent
(desired_action, target_lane, decision_margin, feasible,
self_confidence).

--- Hyperparameter ---
b_max: maximum bonus magnitude this episode.

================================================================
GUIDANCE
================================================================
Use bonuses to express coordination signals MAPLE's scalar reward
cannot capture: e.g. positive on CAVs whose LC out of a bottleneck
would directly relieve capacity, negative on CAVs whose desired LC
into a saturated lane would aggravate the jam. Keep magnitudes
modest (most |b_i| around b_max/2 or less); reserve full |b_max|
for unambiguous cases.

Per-CAV notes only required for non-zero bonuses.
"""


# ============================================================ Single-LLM
SINGLE_LLM_PROMPT = """You are a unified traffic mediator combining the roles of the Sensing
Agent (semantic state interpretation) and Control Agent (per-CAV
coordination scheduling). In one call you produce both the macro-state
and the 3-set coordination schedule. This is an architectural
ablation of the dual-agent decomposition.

Same bounded-channel interface as DAMA -- your output reaches the
controller only via action mask (E_k), priority bonus (P_k), and
negotiation bonus (N_k).

================================================================
OUTPUT CONTRACT
================================================================
Return ONLY a valid JSON object matching the schema below.

SCHEMA:
{
  "reasoning":         "<3-5 sentences>",
  "density_regime":    "<free_flow|congested>",
  "queue_dynamics":    "<balanced|forming|dissipating>",
  "bottleneck_lanes":  [<0-indexed lane ints>],
  "recommended_zeta2": <float in [0,1]>,
  "regime":            "<up_prev|down_rec|bal>",
  "excluded":          [<CAV ids>],
  "priority_set":      [<CAV ids>],
  "negotiation_set":   [<CAV ids>]
}

HARD CONSTRAINTS:
- excluded, priority_set, negotiation_set pairwise disjoint
- regime matches zeta2 (>0.6 → up_prev, <0.4 → down_rec, else bal)
- |excluded| ≤ 20% of active CAVs
- priority_set sparse (≤ 5)

================================================================
INPUTS
================================================================
SAME inputs as the SA + CA combined:
  - Block D (downstream pattern, 6-step trajectory per lane)
  - Block U (upstream g[] per lane)
  - Block F (last 3 SA-interval feedback)
  - Per-CAV intent records (chi_i with intent block)

================================================================
PROCEDURE
================================================================
STEP 1 -- macro classification:
  * density_regime: free_flow if mainline mean density < 0.08 veh/m,
    else congested.
  * queue_dynamics: forming if Σ mainline g > +0.5 veh/s; dissipating
    if < -0.5; else balanced.
  * bottleneck_lanes: lanes with mean_speed < 40 AND density above
    free-flow.
  * recommended_zeta2: per the 6-cell mapping (free_flow+forming →
    [0.60, 0.85]; congested+forming → [0.75, 0.95]; congested+balanced
    → [0.40, 0.60]; etc.).

STEP 2 -- agreement gate per CAV (same four-quadrant rules as DAMA's
CA): system value of intent × self confidence → priority / negotiation
/ excluded / no-op. Reference intent.desired_action,
intent.target_lane, intent.feasible, intent.self_confidence.

STEP 3 -- write a 3-5 sentence rationale citing both the macro
choices (axes + bottleneck lanes + zeta2) and the per-CAV verdicts
for any CAV in E/P/N.

Single-LLM has the same total token budget as SA + CA combined.
"""
