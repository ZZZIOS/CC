#!/usr/bin/env python3
"""Generate a small synthetic survival CSV so the quickstart works without bundled data."""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def generate(path: Path, rows: int = 200, seed: int = 42) -> None:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["duration", "event", "age", "nodes", "grade", "score"])
        for _ in range(rows):
            age = rng.uniform(30, 80)
            nodes = rng.randint(0, 10)
            grade = rng.choice(["low", "medium", "high"])
            score = rng.gauss(0, 1)
            risk = 0.03 * (age - 50) + 0.12 * nodes + 0.15 * score
            duration = max(0.1, round(rng.expovariate(0.15) / max(0.2, 1.0 + risk), 2))
            event = 1 if rng.random() < min(0.95, max(0.05, 0.6 + risk / 10)) else 0
            writer.writerow([duration, event, round(age, 1), nodes, grade, round(score, 3)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="sample.csv")
    parser.add_argument("--rows", type=int, default=200)
    args = parser.parse_args()
    out = Path(args.output)
    generate(out, rows=args.rows)
    print(out)


if __name__ == "__main__":
    main()
