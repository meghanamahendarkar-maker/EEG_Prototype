"""Run from the Neurofield root: python -m research.spatial_trial fit (then test)."""

import argparse, csv, json, hashlib
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from packages.models import checksum
from packages.optimized import MONTAGE, TemporalNet
from packages.spatial import SpatialBank
from research.train import dataset, metrics
from research.optimize import neural

OUT = Path("experiments/spatial-v3")
CFG = dict(
    version=3,
    channels=MONTAGE,
    low=0.5,
    high=38.0,
    rate=160,
    offset=0.0,
    seconds=3.0,
    reject_uv=500.0,
    baseline_samples=240,
)
RUNS = [4, 6, 8, 10, 12, 14]
SEEDS = [101, 202, 303, 404, 505]
SPLITS = dict(
    train=list(range(1, 49)), validation=list(range(49, 57)), test=list(range(57, 65))
)
HP = dict(width=64, dropout=0.45, lr=0.0008, weight_decay=0.006)


def save(p, x):
    p.write_text(json.dumps(x, indent=2))


def writecsv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def get(part):
    audit = {}
    data = dataset(SPLITS[part], RUNS, CFG, audit)
    save(OUT / (part + "-audit.json"), audit)
    return data


def inputs(bank, data, k, shift=0):
    x, y, rows = data
    ix = y < k
    s, e = bank.transform(x[ix], shift)
    return s, e, y[ix], [r for r, ok in zip(rows, ix) if ok]


def ridge_input(rocket, s, e):
    return np.concatenate(
        [rocket.transform(e), s.mean(1), s[:, ::2].reshape(len(s), -1)], axis=1
    )


def classify(folder, s, e):
    m = json.loads((folder / "meta.json").read_text())
    if m["name"] == "MiniRocket":
        rocket, head = joblib.load(folder / "weights.joblib")
        return head.predict(ridge_input(rocket, s, e))
    state = torch.load(folder / "weights.pt", weights_only=True)
    net = TemporalNet(m["name"], m["classes"], HP["width"], HP["dropout"], s.shape[-1])
    net.load_state_dict(state["weights"])
    net.eval()
    with torch.inference_mode():
        z = (torch.from_numpy(s) - state["mean"]) / state["std"]
        return torch.cat([net(batch) for batch in z.split(256)]).argmax(1).numpy()


def fit():
    if (OUT / "lock.json").exists():
        raise FileExistsError("Selection already locked.")
    train = get("train")
    val = get("validation")
    for k in (2, 4):
        dest = OUT / str(k)
        dest.mkdir(exist_ok=True)
        ix = train[1] < k
        bank = SpatialBank().fit(train[0][ix], train[1][ix])
        joblib.dump(bank, dest / "spatial.joblib")
        s, e, y, _ = inputs(bank, train, k)
        a, ae, _, _ = inputs(bank, train, k, 32)
        v, ve, vy, _ = inputs(bank, val, k)
        for name in ["CNN", "DNN", "CNN-LSTM", "MiniRocket"]:
            for seed in SEEDS:
                folder = dest / name / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                if name == "MiniRocket":
                    r = MiniRocketMultivariate(
                        num_kernels=1680, n_jobs=1, random_state=seed
                    ).fit(e)
                    z = np.concatenate([ridge_input(r, s, e), ridge_input(r, a, ae)])
                    valid = ridge_input(r, v, ve)
                    best = -1
                    curve = []
                    for alpha in [10, 100, 1000]:
                        head = make_pipeline(
                            StandardScaler(),
                            RidgeClassifier(
                                alpha=alpha, solver="lsqr", max_iter=500, tol=0.0001
                            ),
                        ).fit(z, np.tile(y, 2))
                        score = metrics(vy, head.predict(valid), k)["balanced_accuracy"]
                        curve.append(
                            dict(alpha=alpha, validation_balanced_accuracy=score)
                        )
                        if score > best:
                            best = score
                            chosen = dict(alpha=alpha)
                            joblib.dump(
                                (r, head), folder / "weights.joblib", compress=3
                            )
                else:
                    chosen, curve, _ = neural(
                        name,
                        k,
                        HP,
                        dict(seed=seed, epochs=40, patience=8, batch_size=128),
                        s,
                        a,
                        v,
                        y,
                        vy,
                        folder / "weights.pt",
                    )
                m = dict(name=name, classes=k, seed=seed, chosen=chosen, curve=curve)
                save(folder / "meta.json", m)
                for split, ss, ee, yy in [
                    ("train", s, e, y),
                    ("validation", v, ve, vy),
                ]:
                    m[split] = metrics(yy, classify(folder, ss, ee), k)
                save(folder / "meta.json", m)
                print(
                    k, name, seed, "validation", m["validation"]["accuracy"], flush=True
                )
    files = [p for p in OUT.glob("*/*/*/*") if p.is_file()] + list(
        OUT.glob("*/spatial.joblib")
    )
    save(OUT / "lock.json", {p.relative_to(OUT).as_posix(): checksum(p) for p in files})


def test():
    lock = json.loads((OUT / "lock.json").read_text())
    assert len([p for p in lock if p.endswith("meta.json")]) == 40
    for p, h in lock.items():
        assert checksum(OUT / p) == h
    data = get("test")
    results = []
    predictions = []
    for k in (2, 4):
        dest = OUT / str(k)
        bank = joblib.load(dest / "spatial.joblib")
        s, e, y, rows = inputs(bank, data, k)
        for path in sorted(dest.glob("*/*/meta.json")):
            m = json.loads(path.read_text())
            pred = classify(path.parent, s, e)
            t = metrics(y, pred, k)
            results.append(
                dict(
                    classes=k,
                    model=m["name"],
                    seed=m["seed"],
                    training=m["train"]["accuracy"],
                    validation=m["validation"]["accuracy"],
                    test=t["accuracy"],
                    balanced_test=t["balanced_accuracy"],
                    macro_f1=t["macro_f1"],
                    test_correct=int((y == pred).sum()),
                    test_trials=len(y),
                )
            )
            predictions.extend(
                dict(classes=k, model=m["name"], seed=m["seed"], **r, prediction=int(p))
                for r, p in zip(rows, pred)
            )
            save(path.parent / "test.json", t)
    writecsv(OUT / "results.csv", results)
    writecsv(OUT / "predictions.csv", predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["fit", "test"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.phase == "fit":
            fit()
        else:
            test()
