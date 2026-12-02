"""Compare the five existing v2 repeats with v3 on shared held-out cue IDs."""

import argparse, csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from packages.models import load, scores
from research.train import dataset
from research.spatial_trial import OUT, RUNS, SPLITS, SEEDS, writecsv


def main(old):
    groups = defaultdict(dict)
    with (OUT / "predictions.csv").open() as fh:
        for r in csv.DictReader(fh):
            key = (int(r["classes"]), r["model"], int(r["seed"]))
            cue = r["recording"], round(float(r["start"]) * 160)
            groups[key][cue] = (int(r["truth"]), int(r["prediction"]))
    compare = []
    cache = {}
    for k in [2, 4]:
        common = set.intersection(
            *(set(rows) for key, rows in groups.items() if key[0] == k)
        )
        earlier = {}
        for name in ["CNN", "DNN", "CNN-LSTM", "MiniRocket"]:
            for seed in SEEDS:
                model, m = load(old / f"{name}-{k}" / str(seed))
                profile = json.dumps(m["preprocess"], sort_keys=True)
                if profile not in cache:
                    cache[profile] = dataset(SPLITS["test"], RUNS, m["preprocess"])
                x, y, rows = cache[profile]
                ix = y < k
                labels = scores(model, name, x[ix]).argmax(1)
                output = {}
                for r, p in zip((r for r, i in zip(rows, ix) if i), labels):
                    cue = r["recording"], round(
                        (r["start"] - m["preprocess"]["offset"]) * 160
                    )
                    output[cue] = (r["truth"], int(p))
                earlier[name, seed] = output
                common.intersection_update(output)
        for (name, seed), old_rows in earlier.items():
            new_rows = groups[k, name, seed]
            assert all(old_rows[c][0] == new_rows[c][0] for c in common)
            a = sum(old_rows[c][0] == old_rows[c][1] for c in common) / len(common)
            b = sum(new_rows[c][0] == new_rows[c][1] for c in common) / len(common)
            compare.append(
                dict(
                    classes=k,
                    model=name,
                    seed=seed,
                    matched_trials=len(common),
                    v2_accuracy=a,
                    v3_accuracy=b,
                    difference_pp=100 * (b - a),
                )
            )
        cache.clear()
    writecsv(OUT / "matched.csv", compare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, default=Path("experiments/five-seeds"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        main(args.old)
