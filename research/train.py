"""Train on disjoint subjects; write a separate immutable experiment directory."""

import argparse, csv, hashlib, json, time
import joblib
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from packages.eeg import CLASSES, DEFAULT, epochs, read
from packages.models import ARCH, NAMES, Net, checksum, features, scores


def dataset(ids, runs, cfg, audit=None):
    xs = []
    ys = []
    rows = []
    for s in ids:
        for r in runs:
            name = f"S{s:03}R{r:02}.edf"
            raw = read(Path("datasets/physionet") / name[:4] / name)
            try:
                x, y, t = epochs(raw, r, cfg)
            except ValueError as exc:
                if (
                    cfg.get("version", 1) < 2
                    or str(exc) != "No usable imagery trials under this configuration."
                ):
                    raise
                if audit is not None:
                    audit[name] = {"accepted": 0, "reason": str(exc)}
                continue
            finally:
                raw.close()
            if audit is not None:
                audit[name] = {"accepted": len(y)}
            xs.append(x)
            ys.append(y)
            rows.extend(
                dict(subject=s, run=r, start=a, truth=int(b), recording=name)
                for a, b in zip(t, y)
            )
    return np.concatenate(xs), np.concatenate(ys), rows


def metrics(y, p, k):
    rep = classification_report(
        y, p, labels=list(range(k)), output_dict=True, zero_division=0
    )
    return dict(
        accuracy=float(np.mean(y == p)),
        balanced_accuracy=float(balanced_accuracy_score(y, p)),
        macro_f1=rep["macro avg"]["f1-score"],
        precision=rep["macro avg"]["precision"],
        recall=rep["macro avg"]["recall"],
        matrix=confusion_matrix(y, p, labels=list(range(k))).tolist(),
        report=rep,
    )


def fit_neural(name, train, val, cfg, k, path):
    x, y, _ = train
    v, vy, _ = val
    if name == "DNN":
        x, v = features(x), features(v)
    z = torch.from_numpy(x)
    vz = torch.from_numpy(v)
    axes = (0,) if name == "DNN" else (0, 2)
    mean = z.mean(axes, keepdim=True)
    std = z.std(axes, keepdim=True).clamp_min(1e-6)
    z = (z - mean) / std
    vz = (vz - mean) / std
    y = torch.tensor(y)
    vy = torch.tensor(vy)
    net = Net(name, len(DEFAULT["channels"]), k)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"])
    loss = torch.nn.CrossEntropyLoss()
    curve = []
    best = float("inf")
    stale = 0
    for ep in range(cfg["epochs"]):
        net.train()
        total = 0.0
        for ids in torch.randperm(len(z)).split(cfg["batch_size"]):
            opt.zero_grad()
            cost = loss(net(z[ids]), y[ids])
            cost.backward()
            opt.step()
            total += cost.item() * len(ids)
        net.eval()
        with torch.no_grad():
            vl = loss(net(vz), vy).item()
        curve.append(dict(epoch=ep + 1, train=total / len(z), validation=vl))
        if vl < best:
            best = vl
            stale = 0
            torch.save(dict(weights=net.state_dict(), mean=mean, std=std), path)
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    state = torch.load(path, weights_only=True)
    net.load_state_dict(state["weights"])
    return (net, mean, std), curve


def train(args):
    cfg = json.loads(Path(args.config).read_text())
    groups = [cfg[k] for k in ("train", "validation", "test")]
    assert len(set(sum(groups, []))) == len(sum(groups, [])), "subject overlap"
    torch.set_num_threads(2)
    runs = [r for r in cfg["runs"] if args.stage == 4 or r in (4, 8, 12)]
    train, val, test = [dataset(ids, runs, DEFAULT) for ids in groups]
    for name in args.models:
        torch.manual_seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        folder = Path(args.out) / f'{name}-{args.stage}-v{cfg["version"]}'
        if folder.exists():
            raise FileExistsError(f"Choose a new output folder or version: {folder}")
        folder.mkdir(parents=True)
        curve = []
        t = time.perf_counter()
        file = "pipeline.joblib" if name == "MiniRocket" else "weights.pt"
        path = folder / file
        if name == "MiniRocket":
            rocket = MiniRocketMultivariate(
                num_kernels=cfg["kernels"], random_state=cfg["seed"], n_jobs=1
            )
            z = rocket.fit_transform(train[0])
            v = rocket.transform(val[0])
            best = -1.0
            for alpha in cfg["ridge_alphas"]:
                pipe = make_pipeline(
                    StandardScaler(), RidgeClassifier(alpha=alpha)
                ).fit(z, train[1])
                acc = balanced_accuracy_score(val[1], pipe.predict(v))
                curve.append(dict(alpha=alpha, validation=float(acc)))
                if acc > best:
                    model = make_pipeline(rocket, *[step for _, step in pipe.steps])
                    best = acc
            joblib.dump(model, path, compress=3)
        else:
            model, curve = fit_neural(name, train, val, cfg, args.stage, path)
        train_seconds = time.perf_counter() - t
        vs = scores(model, name, val[0])
        t = time.perf_counter()
        ss = scores(model, name, test[0])
        ms = (time.perf_counter() - t) * 1000 / len(ss)
        pred = ss.argmax(1)
        y = test[1]
        rows = [dict(**row, prediction=int(p)) for row, p in zip(test[2], pred)]
        grouped = {}
        for key in ["subject", "run"]:
            grouped[key] = {}
            for group in sorted({r[key] for r in rows}):
                ix = np.array([r[key] == group for r in rows])
                grouped[key][str(group)] = dict(
                    n=int(ix.sum()), accuracy=float((pred[ix] == y[ix]).mean())
                )
        report = dict(
            name=name,
            architecture=ARCH[name],
            version=cfg["version"],
            file=file,
            sha256=checksum(path),
            dataset="PhysioNet EEGMMIDB 1.0.0",
            classes=CLASSES[: args.stage],
            preprocess=DEFAULT,
            config=cfg,
            split_sizes=[len(d[0]) for d in [train, val, test]],
            curve=curve,
            validation=metrics(val[1], vs.argmax(1), args.stage),
            test=metrics(y, pred, args.stage),
            groups=grouped,
            train_seconds=train_seconds,
            ms_per_trial=ms,
            heldout_sha256=hashlib.sha256(
                json.dumps(test[2], sort_keys=True).encode()
            ).hexdigest(),
        )
        with (folder / "predictions.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        (folder / "report.json").write_text(json.dumps(report, indent=2))
        print(name, report["test"]["accuracy"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, choices=[2, 4], default=4)
    p.add_argument("--config", default="research/config.json")
    p.add_argument("--out", default="models")
    p.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    train(p.parse_args())
