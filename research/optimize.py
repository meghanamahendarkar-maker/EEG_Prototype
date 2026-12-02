"""Select all eight models using development participants, then score the locked cohort."""

import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sktime.transformations.panel.rocket import MiniRocketMultivariate
from threadpoolctl import threadpool_limits
from packages.eeg import CLASSES
from packages.models import NAMES, checksum, load, scores
from packages.optimized import RocketBundle, TemporalNet, views
from research.train import dataset, metrics

ARCH = {
    "CNN": "Five-band sensorimotor power and correlation → pointwise convolution → depthwise temporal convolution → pooled classifier",
    "DNN": "Five-band power, laterality and correlations → window mean and SD → two dense GELU layers",
    "CNN-LSTM": "Sensorimotor spectral windows → pointwise and depthwise temporal convolutions → bidirectional LSTM → pooled classifier",
    "MiniRocket": "Multivariate MiniRocket on local band-power envelopes plus average spectral features → standardization → ridge",
}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2))


def manifest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def get_cfg(path="research/optimization.json"):
    cfg = json.loads(Path(path).read_text())
    ids = sum([cfg[s] for s in ["train", "validation", "test"]], [])
    if len(set(ids)) != len(ids):
        raise ValueError("Subject overlap")
    return cfg


def cohort(cfg, split, work):
    audit = {}
    data = dataset(cfg[split], cfg["runs"], cfg["preprocess"], audit)
    work.mkdir(parents=True, exist_ok=True)
    dump(work / (split + "-recordings.json"), audit)
    return data


def subset(data, k):
    x, y, rows = data
    ix = y < k
    return x[ix], y[ix], [r for r, keep in zip(rows, ix) if keep]


def evaluate_logits(net, x, y, loss):
    net.eval()
    with torch.inference_mode():
        logits = torch.cat([net(batch) for batch in x.split(256)])
        cost = loss(logits, y).item()
    pred = logits.argmax(1)
    acc = (pred == y).float().mean().item()
    balanced = float(
        np.mean([float((pred[y == c] == c).float().mean()) for c in torch.unique(y)])
    )
    return cost, acc, balanced


def neural(name, k, hp, cfg, train, aug, val, y, vy, path):
    torch.manual_seed(cfg["seed"])
    z = torch.from_numpy(train)
    mean = z.mean((0, 1), keepdim=True)
    std = z.std((0, 1), keepdim=True).clamp_min(1e-4)
    z = (z - mean) / std
    other = (torch.from_numpy(aug) - mean) / std
    v = (torch.from_numpy(val) - mean) / std
    y, vy = torch.tensor(y), torch.tensor(vy)
    net = TemporalNet(name, k, hp["width"], hp["dropout"], z.shape[-1])
    opt = torch.optim.AdamW(
        net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss = torch.nn.CrossEntropyLoss()
    curve = []
    best = (-1.0, -float("inf"))
    selected = 0
    for ep in range(1, cfg["epochs"] + 1):
        net.train()
        lr = opt.param_groups[0]["lr"]
        for ids in torch.randperm(len(y)).split(cfg["batch_size"]):
            b = torch.where(torch.rand(len(ids), 1, 1) < 0.5, z[ids], other[ids])
            opt.zero_grad()
            cost = loss(net(b + 0.04 * torch.randn_like(b)), y[ids])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        tr, ta, _ = evaluate_logits(net, z, y, loss)
        vl, va, ba = evaluate_logits(net, v, vy, loss)
        curve.append(
            dict(
                epoch=ep,
                train=tr,
                validation=vl,
                train_accuracy=ta,
                validation_accuracy=va,
                validation_balanced_accuracy=ba,
                lr=lr,
            )
        )
        scheduler.step(vl)
        if (ba, -vl) > best:
            best = (ba, -vl)
            selected = ep
            torch.save(dict(weights=net.state_dict(), mean=mean, std=std), path)
        if ep - selected >= cfg["patience"]:
            break
    return dict(**hp, epoch=selected), curve, best


def select_models(cfg, work):
    if (work / "selection-lock.json").exists():
        raise ValueError(
            "Selection is already locked. Use a fresh work directory to reproduce."
        )
    tr = cohort(cfg, "train", work)
    va = cohort(cfg, "validation", work)
    a, e = views(tr[0])
    b, f = views(tr[0], 32)
    v, ve = views(va[0])
    for k in (2, 4):
        ii = tr[1] < k
        jj = va[1] < k
        y, vy = tr[1][ii], va[1][jj]
        for name in NAMES:
            folder = work / f"{name}-{k}-v2.0"
            folder.mkdir(exist_ok=True, parents=True)
            start = time.perf_counter()
            best = (-1.0, -float("inf"))
            history = []
            if name == "MiniRocket":
                file = "pipeline.joblib"
                for kernels in cfg["kernels"]:
                    rocket = MiniRocketMultivariate(
                        num_kernels=kernels, n_jobs=1, random_state=cfg["seed"]
                    )
                    rocket.fit(e[ii])
                    bundle = RocketBundle(rocket, None)
                    design = bundle.transform(a[ii], e[ii])
                    alt = bundle.transform(b[ii], f[ii])
                    valid = bundle.transform(v[jj], ve[jj])
                    both = np.concatenate([design, alt])
                    for alpha in cfg["alphas"]:
                        hp = dict(kernels=kernels, alpha=alpha)
                        head = make_pipeline(
                            StandardScaler(),
                            RidgeClassifier(
                                alpha=alpha, solver="lsqr", tol=1e-4, max_iter=500
                            ),
                        ).fit(both, np.tile(y, 2))
                        tm = metrics(y, head.predict(design), k)
                        vm = metrics(vy, head.predict(valid), k)
                        row = dict(
                            **hp,
                            train_accuracy=tm["accuracy"],
                            validation_accuracy=vm["accuracy"],
                            validation=vm["balanced_accuracy"],
                        )
                        history.append(row)
                        rank = (vm["balanced_accuracy"], 0.0)
                        if rank > best:
                            best = rank
                            chosen = hp
                            bundle.head = head
                            joblib.dump(bundle, folder / file, compress=3)
                best_curve = history
            else:
                file = "weights.pt"
                for hp in cfg["candidates"]:
                    chosen_hp, curve, rank = neural(
                        name,
                        k,
                        hp,
                        cfg,
                        a[ii],
                        b[ii],
                        v[jj],
                        y,
                        vy,
                        folder / "temporary.pt",
                    )
                    history.append(dict(settings=chosen_hp, curve=curve))
                    if rank > best:
                        best = rank
                        chosen = chosen_hp
                        best_curve = curve
                        shutil.copyfile(folder / "temporary.pt", folder / file)
                (folder / "temporary.pt").unlink()
            report = dict(
                name=name,
                architecture=ARCH[name],
                version="2.0",
                representation="motor-bands-v2",
                file=file,
                sha256=checksum(folder / file),
                dataset="PhysioNet EEGMMIDB 1.0.0",
                classes=CLASSES[:k],
                preprocess=cfg["preprocess"],
                config=cfg,
                candidates=history,
                selected=chosen,
                curve=best_curve,
                train_seconds=time.perf_counter() - start,
            )
            dump(folder / "report.json", report)
            model, _ = load(folder)
            for key, data in [("training", tr), ("validation", va)]:
                xx, yy, rows = subset(data, k)
                report[key] = metrics(yy, scores(model, name, xx).argmax(1), k)
                report[key + "_sha256"] = manifest(rows)
            report["development_sizes"] = [len(y), len(vy)]
            dump(folder / "report.json", report)
            print(
                "Selected",
                k,
                name,
                chosen,
                "validation",
                report["validation"]["accuracy"],
                flush=True,
            )
    dump(
        work / "selection-lock.json",
        {p.parent.name: checksum(p) for p in sorted(work.glob("*/report.json"))},
    )


def finalize(cfg, work, out):
    lock = json.loads((work / "selection-lock.json").read_text())
    if set(lock) != {f"{name}-{k}-v2.0" for name in NAMES for k in (2, 4)}:
        raise ValueError("Incomplete selection")
    for key, digest in lock.items():
        if checksum(work / key / "report.json") != digest:
            raise ValueError("Selection changed")
        if (out / key).exists():
            raise FileExistsError(out / key)
        m = json.loads((work / key / "report.json").read_text())
        if (
            dict(cfg, preprocess=m["preprocess"]) != m["config"]
            or checksum(work / key / m["file"]) != m["sha256"]
        ):
            raise ValueError("Config or weights changed")
    # Some selected bundles include pre-cue context. Ensure identical evaluation IDs.
    heldout = {}
    for key in lock:
        m = json.loads((work / key / "report.json").read_text())
        profile = json.dumps(m["preprocess"], sort_keys=True)
        if profile not in heldout:
            sample = cohort(dict(cfg, preprocess=m["preprocess"]), "test", work)
            if heldout and manifest(sample[2]) != manifest(
                next(iter(heldout.values()))[2]
            ):
                raise ValueError("Incompatible test trial manifests")
            heldout[profile] = sample
    for key in lock:
        source = work / key
        model, m = load(source)
        k = len(m["classes"])
        x, y, rows = subset(heldout[json.dumps(m["preprocess"], sort_keys=True)], k)
        ts = time.perf_counter()
        pred = scores(model, m["name"], x).argmax(1)
        m["ms_per_trial"] = (time.perf_counter() - ts) * 1000 / len(x)
        m["test"] = metrics(y, pred, k)
        m["heldout_sha256"] = manifest(rows)
        m["split_sizes"] = m["development_sizes"] + [len(y)]
        m["groups"] = {}
        for group in ("subject", "run"):
            stat = {}
            vals = np.array([r[group] for r in rows])
            for val in np.unique(vals):
                ix = vals == val
                stat[str(val)] = dict(
                    n=int(ix.sum()), accuracy=float(np.mean(pred[ix] == y[ix]))
                )
            m["groups"][group] = stat
        folder = out / key
        folder.mkdir(parents=True)
        shutil.copyfile(source / m["file"], folder / m["file"])
        shutil.copyfile(source / "report.json", folder / "locked-selection.json")
        with (folder / "predictions.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[*rows[0], "prediction"])
            writer.writeheader()
            writer.writerows(
                dict(**row, prediction=int(p)) for row, p in zip(rows, pred)
            )
        dump(folder / "report.json", m)
        print(key, "test accuracy", m["test"]["accuracy"], flush=True)
    shutil.copyfile(work / "selection-lock.json", out / "v2-selection-lock.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["select", "finalize"])
    p.add_argument("--config", default="research/optimization.json")
    p.add_argument("--work", type=Path, default=Path("experiments/optimization"))
    p.add_argument("--out", type=Path, default=Path("models"))
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cfg = get_cfg(args.config)
    with threadpool_limits(limits=1, user_api="blas"):
        if args.phase == "select":
            select_models(cfg, args.work)
        else:
            finalize(cfg, args.work, args.out)
