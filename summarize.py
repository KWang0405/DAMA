"""Summarize the archived CSV or a directory of episode JSON files."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def read_rows(path):
    if path.is_dir():
        for file in sorted(path.glob("*_scen*_s*.json")):
            yield json.loads(file.read_text())
    else:
        with path.open(newline="") as source:
            yield from csv.DictReader(source)


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = (row.get("scenario", "III"), row["method"], row.get("sim_end", 80),
               row.get("warmup", 15))
        seed = int(row["seed"])
        if seed in groups[key]:
            raise ValueError(f"Duplicate seed {seed} for {key}")
        groups[key][seed] = row
    if not groups:
        raise ValueError("No episodes found")
    print("Scenario / end / warmup    Method                     n   Arrivals ± SD   Brakes   Collision flags")
    for (scenario, method, end, warmup), runs in groups.items():
        arrivals = [int(r["throughput"]) for r in runs.values()]
        brakes = mean(int(r["n_emergency_brakes"]) for r in runs.values())
        flags = sum(int(r["n_collisions"]) for r in runs.values())
        sd = f"{stdev(arrivals):.1f}" if len(runs) > 1 else "—"
        label = f"{scenario} / {end}s / {warmup}s"
        print(f"{label:26} {method:25} {len(runs):3}   {mean(arrivals):5.1f} ± {sd:>3} "
              f"  {brakes:7.1f}   {flags:5}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("benchmarks/scenario_III.csv"))
    summarize(read_rows(parser.parse_args().path))
