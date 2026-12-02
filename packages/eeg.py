"""PhysioNet EEGMMIDB adapter. Model inputs are microvolts at 160 Hz."""

import re
from pathlib import Path
import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

CLASSES = ["Left fist", "Right fist", "Both fists", "Both feet"]
CHANNELS = ["FC3", "FCZ", "FC4", "C3", "CZ", "C4", "CP3", "CPZ", "CP4"]
DEFAULT = dict(
    version=1,
    channels=CHANNELS,
    low=8.0,
    high=30.0,
    rate=160,
    offset=0.5,
    seconds=3.0,
    reject_uv=350.0,
)
RUNS = {4: (0, 1), 8: (0, 1), 12: (0, 1), 6: (2, 3), 10: (2, 3), 14: (2, 3)}


def context(name):
    match = re.fullmatch(r"S(\d{3})R(\d{2})\.edf", Path(name).name, re.I)
    return (int(match[1]), int(match[2])) if match else (None, None)


def read(path):
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    raw.rename_channels({c: c.strip(". ").upper() for c in raw.ch_names})
    return raw


def events(raw, run):
    return [
        dict(
            start=float(a["onset"]),
            duration=float(a["duration"]),
            label=RUNS[run][int(a["description"][1]) - 1],
        )
        for a in raw.annotations
        if run in RUNS and a["description"] in ("T1", "T2")
    ]


def metadata(raw, name):
    subject, run = context(name)
    trials = events(raw, run)
    return dict(
        name=name,
        subject=subject,
        run=run,
        session=None,
        rate=raw.info["sfreq"],
        duration=raw.n_times / raw.info["sfreq"],
        channels=raw.ch_names,
        trials=trials,
    )


def signals(raw, cfg):
    missing = set(cfg["channels"]) - set(raw.ch_names)
    if missing:
        raise ValueError(f"Missing required channels: {sorted(missing)}")
    selected = raw.copy().pick(cfg["channels"]).load_data(verbose=False)
    if selected.info["sfreq"] != cfg["rate"]:
        selected.resample(cfg["rate"], verbose=False)
    x = selected.get_data() * 1e6
    sos = butter(
        4, [cfg["low"], cfg["high"]], fs=cfg["rate"], btype="bandpass", output="sos"
    )
    return x, sosfiltfilt(sos, x, axis=-1)


def epochs(raw, run, cfg=DEFAULT):
    if run not in RUNS:
        raise ValueError("Use a PhysioNet imagery run with SxxxRyy.edf naming.")
    _, x = signals(raw, cfg)
    data = []
    labels = []
    starts = []
    for ev in events(raw, run):
        if ev["duration"] + 1e-6 < cfg["offset"] + cfg["seconds"]:
            continue
        start = ev["start"] + cfg["offset"]
        i = round(start * cfg["rate"])
        n = round(cfg["seconds"] * cfg["rate"])
        trial = x[:, i : i + n]
        if trial.shape[1] != n or not np.isfinite(trial).all():
            continue
        if cfg["reject_uv"] and np.ptp(trial, axis=1).max() > cfg["reject_uv"]:
            continue
        if cfg.get("baseline_samples"):
            end = round((ev["start"] - 0.25) * cfg["rate"])
            begin = end - cfg["baseline_samples"]
            if begin < 0:
                raise ValueError("Insufficient pre-cue baseline for this recording.")
            trial = np.concatenate([trial, x[:, begin:end]], axis=-1)
        data.append(trial)
        labels.append(ev["label"])
        starts.append(start)
    if not data:
        raise ValueError("No usable imagery trials under this configuration.")
    return np.asarray(data, dtype="float32"), np.array(labels), starts
