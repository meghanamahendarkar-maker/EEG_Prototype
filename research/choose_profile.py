"""Freeze the best validation checkpoint across the two preprocessing profiles."""

import argparse
import json
import shutil
from pathlib import Path
from packages.models import checksum
from research.optimize import dump, get_cfg


def rank(m):
    if m["name"] == "MiniRocket":
        return max((r["validation"], 0.0) for r in m["curve"])
    r = m["curve"][m["selected"]["epoch"] - 1]
    return r["validation_balanced_accuracy"], -r["validation"]


def merge(first, second, out):
    inputs = [first, second]
    locks = [json.loads((p / "selection-lock.json").read_text()) for p in inputs]
    if set(locks[0]) != set(locks[1]) or len(locks[0]) != 8:
        raise ValueError("Incomplete selection sweeps")
    if out.exists():
        raise FileExistsError(out)
    for key in locks[0]:
        candidates = []
        for folder, lock in zip(inputs, locks):
            rp = folder / key / "report.json"
            if checksum(rp) != lock[key]:
                raise ValueError("Development report changed")
            m = json.loads(rp.read_text())
            if checksum(folder / key / m["file"]) != m["sha256"]:
                raise ValueError("Checkpoint changed")
            candidates.append(m)
        if any(
            candidates[0][x] != candidates[1][x]
            for x in ["training_sha256", "validation_sha256", "development_sizes"]
        ):
            raise ValueError("Unequal validation cohorts")
        index = max(range(2), key=lambda i: rank(candidates[i]))
        m = dict(candidates[index])
        profile = ["Imagery window", "Pre-cue referenced"]
        m["selected"] = dict(m["selected"], profile=profile[index])
        m["candidates"] = [
            dict(row, profile=prof)
            for prof, model in zip(profile, candidates)
            for row in model["candidates"]
        ]
        m["profile_comparison"] = [
            dict(
                profile=prof,
                selected=model["selected"],
                validation=model["validation"],
                training=model["training"],
                selection_hash=l[key],
            )
            for prof, model, l in zip(profile, candidates, locks)
        ]
        m["train_seconds"] = sum(model["train_seconds"] for model in candidates)
        m["config"] = dict(get_cfg(), preprocess=m["preprocess"])
        folder = out / key
        folder.mkdir(parents=True)
        shutil.copyfile(inputs[index] / key / m["file"], folder / m["file"])
        dump(folder / "report.json", m)
        print(
            key,
            profile[index],
            m["training"]["accuracy"],
            m["validation"]["accuracy"],
            flush=True,
        )
    dump(
        out / "selection-lock.json",
        {p.parent.name: checksum(p) for p in sorted(out.glob("*/report.json"))},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--first", type=Path, default=Path("experiments/optimization"))
    p.add_argument("--second", type=Path, default=Path("experiments/baseline"))
    p.add_argument("--out", type=Path, default=Path("experiments/locked"))
    a = p.parse_args()
    merge(a.first, a.second, a.out)
