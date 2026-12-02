"""Warm batch inference on one real EDF. RSS covers the whole worker process."""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np
import psutil
from packages.eeg import read, epochs
from packages.models import load, scores, torch


def measure(folder):
    torch.set_num_threads(2)
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.005):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        model, m = load(folder)
        with read("samples/S011R04.edf") as raw:
            x, _, _ = epochs(raw, 4, m["preprocess"])
        scores(model, m["name"], x)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            scores(model, m["name"], x)
            times.append((time.perf_counter() - start) * 1000)
        return dict(
            recording="S011R04.edf",
            trials=len(x),
            batch_ms_median=float(np.median(times)),
            batch_ms_per_trial=float(np.median(times) / len(x)),
            repeats=5,
            sampled_process_peak_mib=round(peak[0] / 1024**2, 1),
            rss_interval_ms=5,
        )
    finally:
        stop.set()
        sampler.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    if args.folder:
        result = measure(args.folder)
        (args.folder / "benchmark.json").write_text(json.dumps(result, indent=2))
    else:
        for report in sorted(Path("models").glob("*/report.json")):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "research.benchmark",
                    "--folder",
                    str(report.parent),
                ],
                check=True,
            )
