"""Train and lock independent five-seed ensembles before scoring held-out subjects."""

import argparse, json
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from threadpoolctl import threadpool_limits
from packages.covariance import CovarianceBank
from packages.models import checksum
from packages.optimized import TemporalNet
from research.optimize import neural
from research.train import dataset, metrics
from research.spatial_trial import CFG, RUNS, SEEDS, save, writecsv, ridge_input

ROOT = Path("experiments/covariance-v4")
PARTS = dict(
    train=list(range(1, 65)), validation=list(range(65, 73)), test=list(range(73, 81))
)
HP = dict(width=64, dropout=0.5, lr=0.001, weight_decay=0.01)
NAMES = ["CNN", "DNN", "MiniRocket", "CNN-LSTM"]


def features(split, bank=None):
    audit = {}
    x, y, rows = dataset(PARTS[split], RUNS, CFG, audit)
    save(ROOT / (split + "-audit.json"), audit)
    if bank is None:
        bank = CovarianceBank().fit(x)
        joblib.dump(bank, ROOT / "reference.joblib")
    s, e = bank.transform(x)
    augmented = bank.transform(x, 32) if split == "train" else None
    return s, e, y, rows, augmented


def score(folder, name, k, s, e):
    if name == "MiniRocket":
        rocket, head = joblib.load(folder / "weights.joblib")
        margin = head.decision_function(ridge_input(rocket, s, e))
        return np.c_[-margin, margin] if k == 2 else margin
    st = torch.load(folder / "weights.pt", weights_only=True)
    net = TemporalNet(name, k, HP["width"], HP["dropout"], s.shape[-1])
    net.load_state_dict(st["weights"])
    net.eval()
    with torch.inference_mode():
        z = (torch.from_numpy(s) - st["mean"]) / st["std"]
        return torch.cat([net(b) for b in z.split(256)]).numpy()


def fit():
    if (ROOT / "lock.json").exists():
        raise FileExistsError("Use a fresh output directory.")
    s, e, y, _, (aug, ae) = features("train")
    v, ve, vy, _, _ = features("validation", joblib.load(ROOT / "reference.joblib"))
    for k in [2, 4]:
        ix = y < k
        jx = vy < k
        for name in NAMES:
            tr = []
            va = []
            for seed in SEEDS:
                folder = ROOT / str(k) / name / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                if name == "MiniRocket":
                    r = MiniRocketMultivariate(
                        num_kernels=1680, random_state=seed, n_jobs=1
                    ).fit(e[ix])
                    z = np.concatenate(
                        [ridge_input(r, s[ix], e[ix]), ridge_input(r, aug[ix], ae[ix])]
                    )
                    valid = ridge_input(r, v[jx], ve[jx])
                    best = -1
                    curve = []
                    for alpha in [10, 100, 1000]:
                        head = make_pipeline(
                            StandardScaler(),
                            RidgeClassifier(
                                alpha=alpha, solver="lsqr", max_iter=500, tol=0.0001
                            ),
                        ).fit(z, np.tile(y[ix], 2))
                        ba = metrics(vy[jx], head.predict(valid), k)[
                            "balanced_accuracy"
                        ]
                        curve.append(dict(alpha=alpha, validation_balanced_accuracy=ba))
                        if ba > best:
                            best = ba
                            chosen = dict(alpha=alpha)
                            joblib.dump(
                                (r, head), folder / "weights.joblib", compress=3
                            )
                else:
                    chosen, curve, _ = neural(
                        name,
                        k,
                        HP,
                        dict(seed=seed, epochs=35, patience=8, batch_size=128),
                        s[ix],
                        aug[ix],
                        v[jx],
                        y[ix],
                        vy[jx],
                        folder / "weights.pt",
                    )
                a = score(folder, name, k, s[ix], e[ix])
                b = score(folder, name, k, v[jx], ve[jx])
                # Each seed contributes equally after accounting for its training score scale.
                scale = max(float(np.std(a - a.mean(1, keepdims=True))), 1e-6)
                tr.append(a / scale)
                va.append(b / scale)
                save(
                    folder / "development.json",
                    dict(
                        scale=scale,
                        chosen=chosen,
                        curve=curve,
                        train=metrics(y[ix], a.argmax(1), k),
                        validation=metrics(vy[jx], b.argmax(1), k),
                    ),
                )
                print(k, name, seed, flush=True)
            save(
                folder.parent / "ensemble.json",
                dict(
                    train=metrics(y[ix], np.mean(tr, 0).argmax(1), k),
                    validation=metrics(vy[jx], np.mean(va, 0).argmax(1), k),
                ),
            )
    save(
        ROOT / "lock.json",
        {
            p.relative_to(ROOT).as_posix(): checksum(p)
            for p in ROOT.rglob("*")
            if p.is_file()
        },
    )


def test():
    lock = json.loads((ROOT / "lock.json").read_text())
    assert len([k for k in lock if k.endswith("development.json")]) == 40
    for path, h in lock.items():
        if checksum(ROOT / path) != h:
            raise ValueError("Development artifact changed")
    s, e, y, rows, _ = features("test", joblib.load(ROOT / "reference.joblib"))
    results = []
    predictions = []
    for k in [2, 4]:
        ix = y < k
        for name in NAMES:
            root = ROOT / str(k) / name
            scores = []
            for seed in SEEDS:
                folder = root / str(seed)
                meta = json.loads((folder / "development.json").read_text())
                a = score(folder, name, k, s[ix], e[ix])
                scores.append(a / meta["scale"])
                save(folder / "test.json", metrics(y[ix], a.argmax(1), k))
            pred = np.mean(scores, 0).argmax(1)
            t = metrics(y[ix], pred, k)
            save(root / "test.json", t)
            m = json.loads((root / "ensemble.json").read_text())
            results.append(
                dict(
                    classes=k,
                    model=name,
                    training_pct=100 * m["train"]["accuracy"],
                    validation_pct=100 * m["validation"]["accuracy"],
                    test_prediction_pct=100 * t["accuracy"],
                    balanced_test_pct=100 * t["balanced_accuracy"],
                    macro_f1=t["macro_f1"],
                    test_correct=int((y[ix] == pred).sum()),
                    test_trials=len(pred),
                )
            )
            predictions.extend(
                dict(classes=k, model=name, **r, prediction=int(p))
                for r, p in zip([r for r, ok in zip(rows, ix) if ok], pred)
            )
    writecsv(ROOT / "results.csv", results)
    writecsv(ROOT / "predictions.csv", predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["fit", "test"])
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.phase == "fit":
            fit()
        else:
            test()
