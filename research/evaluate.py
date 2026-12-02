"""Re-evaluate a saved bundle on exactly its configured held-out subjects."""

import argparse, json
from pathlib import Path
from research.train import dataset, metrics
from packages.models import load, scores, torch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    model, m = load(args.folder)
    k = len(m["classes"])
    runs = [r for r in m["config"]["runs"] if k == 4 or r in (4, 8, 12)]
    x, y, rows = dataset(m["config"]["test"], runs, m["preprocess"])
    print(json.dumps(metrics(y, scores(model, m["name"], x).argmax(1), k), indent=2))
