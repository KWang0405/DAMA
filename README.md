# DAMA · Dual-Agent Mediation for Mixed-Autonomy Traffic

**How can a language model help vehicles merge without choosing every lane change?** DAMA separates traffic sensing from vehicle coordination. Two agents interpret congestion and recommend which vehicles should wait, take priority or cooperate. SUMO's lane-change model executes the maneuvers.

This repository contains a Python / TraCI simulation, the agent prompts, three LLM baselines, a no-lane-change baseline and an archived benchmark. The scenario is a 420 m freeway weaving section where entering and exiting traffic share the same road.

[Explore results](#scenario-iii-results) · [Run offline](#run-offline) · [Inspect the control loop](src/dama_runtime.py) · [Read the prompts](prompts/)

## How it works

```mermaid
flowchart LR
    S["SUMO · 1 s steps"] -->|Lane speed and density| A["Sensing agent · 15 s"]
    A -->|Congestion and bottlenecks| B["Control agent · 5 s"]
    S -->|Vehicle intents| B
    B --> G["Validate IDs, resolve conflicts and cap exclusions"]
    G -->|Lane-change constraints and incentives| S
    S -->|Observed outcomes| M["Reflection and memory"]
    M -.-> A
    M -.-> B
```

For example, two vehicles may want to enter the same congested lane. The coordinator can temporarily block one vehicle's lane change, encourage another to move, or ask a neighbor to cooperate. The [validator](src/ca_client.py) removes inactive IDs and resolves overlap in that order. Exclusions are capped at 20% of active connected and automated vehicles by default. The [policy](src/policies.py) applies the resulting constraints and adjusts SUMO's speed-gain and cooperation parameters.

## Scenario III results

Historical simulations used 10 matched seeds per method, 80 seconds per episode, a 15-second warm-up, nominal demand of 12,000 vehicles/hour and 50% automated-vehicle penetration in the main through flow.

| Method | Arrivals per episode ↑ | Hard-braking count ↓ | Collision flags ↓ |
|:--|--:|--:|--:|
| No lane changes for controlled vehicles (NLC) | 20.4 ± 1.9 | 130.2 | 0 |
| LLM-Direct | 16.9 ± 3.0 | 181.9 | 38 |
| LLM-Override | 15.8 ± 1.5 | 208.9 | 2 |
| LLM-Reward | 19.7 ± 1.5 | 181.1 | 0 |
| **DAMA on SUMO** | **20.1 ± 2.6** | **145.0** | **0** |
| DAMA on SUMO, earlier boost settings | 21.2 ± 2.3 | 132.1 | 0 |

In the main archive, DAMA averaged 145 hard-braking observations per episode versus 181.1 for LLM-Reward, about **20% fewer**. NLC recorded the lowest braking count. The earlier boost experiment is shown separately because the choice of lane-change parameters affects the comparison.

- **Arrivals** count completed trips over the whole episode, reported as mean ± sample standard deviation.
- **Hard braking** counts vehicle-steps with acceleration below −3 m/s² after warm-up, averaged across episodes. A sustained deceleration can count more than once.
- **Collision flags** sum the number of vehicles SUMO marked as colliding at each post-warm-up step across all seeds. These counts cannot establish real-world safety.

Recalculate the table from [60 archived rows](benchmarks/scenario_III.csv) using only Python's standard library.

```sh
python3 summarize.py
```

The first five rows come from the archived `safety_80s` runs. The last row comes from `safety_80s_old_boost`. The archive lacks a complete model and parameter manifest. Exact replay of these historical runs is unverified.

## Run offline

Install [Eclipse SUMO](https://sumo.dlr.de/docs/Downloads.php) and use Python 3.9 or newer. The local smoke test used SUMO 1.22.0, Python 3.9, TraCI 1.27.0 and OpenAI SDK 2.24.0. Set `SUMO_HOME` to the installation directory containing `bin/sumo` if needed.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_table2.py --methods demo nlc --seeds 11
python summarize.py results
```

The demo runs real SUMO traffic with a fixed congestion signal, a [deterministic coordinator](src/smm_gate.py) and reflection disabled. It makes no API requests. On the tested machine, seed 11 produced 24 arrivals for the demo and 22 for NLC. Use these as installation checks only. The demo is separate from the LLM benchmark.

## Run the live agents

Set `OPENAI_API_KEY` in your shell or secret manager. Live runs send simulated traffic observations to the model provider and incur API charges. The default model is `gpt-4o`. Override it with `SA_MODEL`, `CA_MODEL`, `REFLECTION_MODEL` and `BASELINE_MODEL` as needed. Choose a model that supports Chat Completions with JSON mode.

```sh
# One live episode
python reproduce_table2.py --methods dama_on_sumo --seeds 11 --out-dir results/live

# Five methods × ten seeds, including 40 API-backed episodes
python reproduce_table2.py --sweep --out-dir results/sweep
python summarize.py results/sweep
```

Each JSON file records a method, scenario and seed. Inspect `n_sa_fallback`, `n_ca_fallback` and `n_reflect_fallback` before comparing results. The runner skips existing JSON files. Use a fresh output directory when changing models or parameters. Run sweeps sequentially because they share intermediate SUMO files.

## Development

```sh
python -m unittest discover -s tests -v
```

Tests cover regime boundaries, conflicting vehicle assignments, exclusion caps, matching seeds and all six execution paths. Integration tests start SUMO locally and mock the model responses.

| Component | Entry point |
|---|---|
| Traffic generation and TraCI session | [sumo_env.py](src/sumo_env.py) |
| Vehicle intent features | [intent.py](src/intent.py) |
| Sensing and coordination | [sa_client.py](src/sa_client.py) · [ca_client.py](src/ca_client.py) |
| Feedback across control intervals | [reflection.py](src/reflection.py) · [memory.py](src/memory.py) |
| Competing LLM policies | [baseline_runtime.py](src/baseline_runtime.py) |

This research package focuses on the SUMO lane-change controller. MAPPO training, checkpoints, raw datasets and cross-domain sweeps are outside its scope. It is intended for simulation research only.
