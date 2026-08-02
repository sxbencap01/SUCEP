from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np


RECIPE_TEMPLATES = np.array([
    [125, 145, 165, 178, 188, 198, 208, 238, 246, 215, 78],
    [118, 138, 158, 172, 184, 194, 206, 236, 244, 210, 84],
    [132, 152, 170, 182, 192, 202, 214, 240, 248, 218, 72],
    [110, 132, 154, 168, 180, 192, 204, 234, 242, 206, 92],
], dtype=float)


def create_toy_db(path: Path, n_jobs: int = 48, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript((Path(__file__).resolve().parent / "schema.sql").read_text(encoding="utf-8"))
        no_id = 1
        for j in range(n_jobs):
            family = f"TOY{j % 6:02d}"
            job = f"{family}-JOB{j:04d}"
            length = float(rng.uniform(90, 260))
            width = float(rng.uniform(70, 180))
            height = float(rng.uniform(0.8, 2.2))
            conn.execute("INSERT INTO drawing(JobName, length, width, height) VALUES (?, ?, ?, ?)", (job, length, width, height))
            template = RECIPE_TEMPLATES[j % len(RECIPE_TEMPLATES)].copy()
            template[:10] += rng.normal(0, 1.5, 10)
            template[10] += rng.normal(0, 2.0)
            comp_count = int(rng.integers(120, 620))
            for _ in range(comp_count):
                part = f"PN{rng.integers(1, 55):03d}"
                pad = f"PAD{rng.integers(1, 850):04d}"
                x = float(rng.uniform(0, length))
                y = float(rng.uniform(0, width))
                good_prob = 0.94 - 0.04 * (j % 4 == 0) - 0.02 * (comp_count > 450)
                judge = "G" if rng.random() < good_prob else "T"
                conn.execute(
                    "INSERT INTO HLH_NEW(ID, temperature_0, temperature_1, temperature_2, temperature_3, temperature_4, temperature_5, temperature_6, temperature_7, temperature_8, temperature_9, speed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (no_id, *[float(x) for x in template]),
                )
                conn.execute(
                    "INSERT INTO aoi_all(no_id, JobName, partNumber, padID, pos_x, pos_y, JudgeRes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (no_id, job, part, pad, x, y, judge),
                )
                no_id += 1
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "toy_reflow_smt.db"))
    parser.add_argument("--jobs", type=int, default=48)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    create_toy_db(Path(args.output), n_jobs=args.jobs, seed=args.seed)
    print(args.output)


if __name__ == "__main__":
    main()


