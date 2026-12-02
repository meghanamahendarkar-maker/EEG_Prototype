"""Freeze genuine example signals, metrics and saved model outputs for browser playback."""

import base64, json
from packages.store import ROOT, bundles
from packages.eeg import CHANNELS, CLASSES, DEFAULT, epochs, metadata, read, signals
from packages.models import load, scores, torch


def main():
    torch.set_num_threads(2)
    path = ROOT / "samples/S011R04.edf"
    with read(path) as raw:
        rec = metadata(raw, path.name)
        a, b = signals(raw, DEFAULT)
    models = bundles()
    result = {}
    for key, m in models.items():
        model, _ = load(ROOT / "models" / key)
        with read(path) as raw:
            x, y, t = epochs(raw, 4, m["preprocess"])
        ss = scores(model, m["name"], x)
        result[key] = [
            dict(
                start=v,
                prediction=CLASSES[a.argmax()],
                annotation=CLASSES[label],
                scores=a.tolist(),
            )
            for a, label, v in zip(ss, y, t)
        ]
    encode = lambda x: base64.b64encode(
        (x * 10).round().clip(-32768, 32767).astype("<i2").tobytes()
    ).decode()
    demo = dict(
        rec=dict(id="example", **rec),
        channels=CHANNELS,
        length=a.shape[1],
        raw=encode(a),
        filtered=encode(b),
        models=list(models.values()),
        results=result,
        csv={
            key: (ROOT / "models" / key / "predictions.csv").read_text()
            for key in models
        },
    )
    (ROOT / "apps/web/src/demo.json").write_text(
        json.dumps(demo, separators=(",", ":"))
    )


if __name__ == "__main__":
    main()
