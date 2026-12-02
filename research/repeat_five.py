"""Repeat the v2 selected architectures with five seeds on fixed subject splits."""

import csv
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from threadpoolctl import threadpool_limits
from packages.models import load, checksum
from packages.optimized import RocketBundle, views
from research.optimize import neural, manifest
from research.train import dataset

SEEDS = [101, 202, 303, 404, 505]
OUT = Path("experiments/five-seeds")


def csv_write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def features_for(meta):
    batches = {}
    for split in ["train", "validation", "test"]:
        x, y, rows = dataset(
            meta["config"][split], meta["config"]["runs"], meta["preprocess"]
        )
        seq, env = views(x)
        batches[split] = (seq, env, y, rows)
        if split == "train":
            batches["augmented"] = views(x, 32)
    return batches


def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    predictions = []
    templates = [
        json.loads(p.read_text())
        for p in sorted(Path("models").glob("*-v2.0/report.json"))
    ]
    for baseline in [False, True]:
        models = [
            m
            for m in templates
            if bool(m["preprocess"].get("baseline_samples")) == baseline
        ]
        batches = features_for(models[0])
        for m in models:
            name = m["name"]
            k = len(m["classes"])
            parts = {}
            for split in ["train", "validation", "test"]:
                s, e, y, rows = batches[split]
                ix = y < k
                parts[split] = (s[ix], e[ix], y[ix], [r for r, i in zip(rows, ix) if i])
            seq, env, y, _ = parts["train"]
            v, _, vy, _ = parts["validation"]
            tix = batches["train"][2] < k
            aug_seq, aug_env = [z[tix] for z in batches["augmented"]]
            assert manifest(parts["test"][3]) == m["heldout_sha256"]
            hp = {key: value for key, value in m["selected"].items() if key != "epoch"}
            for i, seed in enumerate(SEEDS, 1):
                folder = OUT / f"{name}-{k}" / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / m["file"]
                cfg = dict(m["config"], seed=seed)
                if name == "MiniRocket":
                    transform = MiniRocketMultivariate(
                        num_kernels=hp["kernels"], random_state=seed, n_jobs=1
                    )
                    transform.fit(env)
                    fit = RocketBundle(transform, None)
                    train_design = np.concatenate(
                        [fit.transform(seq, env), fit.transform(aug_seq, aug_env)]
                    )
                    fit.head = make_pipeline(
                        StandardScaler(),
                        RidgeClassifier(
                            alpha=hp["alpha"], solver="lsqr", tol=1e-4, max_iter=500
                        ),
                    ).fit(train_design, np.tile(y, 2))
                    joblib.dump(fit, path, compress=3)
                    selected = hp
                    curve = []
                else:
                    selected, curve, _ = neural(
                        name, k, hp, cfg, seq, aug_seq, v, y, vy, path
                    )
                meta = {
                    key: m[key]
                    for key in [
                        "name",
                        "representation",
                        "version",
                        "dataset",
                        "architecture",
                        "classes",
                        "preprocess",
                        "file",
                    ]
                }
                meta.update(
                    config=cfg,
                    seed=seed,
                    selected=selected,
                    curve=curve,
                    sha256=checksum(path),
                )
                (folder / "report.json").write_text(json.dumps(meta, indent=2))
                fitted, _ = load(folder)
                record = dict(task=k, model=name, run=i, seed=seed)
                for split, (s, e, truth, rows) in parts.items():
                    if name == "MiniRocket":
                        pred = fitted.head.predict(fitted.transform(s, e))
                    else:
                        net, mean, std = fitted
                        with torch.inference_mode():
                            pred = (
                                net((torch.from_numpy(s) - mean) / std)
                                .argmax(1)
                                .numpy()
                            )
                    record[split + "_correct"] = int((truth == pred).sum())
                    record[split + "_trials"] = len(truth)
                    record[split + "_accuracy"] = record[split + "_correct"] / len(
                        truth
                    )
                    for row, p in zip(rows, pred):
                        predictions.append(
                            dict(
                                task=k,
                                model=name,
                                seed=seed,
                                split=split,
                                **row,
                                prediction=int(p),
                            )
                        )
                record["same_data_test_accuracy"] = record["train_accuracy"]
                records.append(record)
                csv_write(OUT / "run-results.csv", records)
                print(name, k, seed, "completed", flush=True)
    csv_write(OUT / "predictions.csv", predictions)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
