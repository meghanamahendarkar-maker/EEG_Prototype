import hashlib
from pathlib import Path
import json
import joblib
import numpy as np
from scipy.signal import welch
import torch
from torch import nn

NAMES = ["CNN", "DNN", "MiniRocket", "CNN-LSTM"]
ARCH = {
    "CNN": "Temporal convolution → spatial convolution → squared activation → pooled log power → linear head",
    "DNN": "Welch log band power → standardized features → dense 64 → dense 32 → classifier",
    "MiniRocket": "Multivariate MiniRocket → standardized kernel features → ridge classifier",
    "CNN-LSTM": "Temporal and spatial convolutions → pooled log power sequence → LSTM → linear head",
}


def features(x):
    f, p = welch(x, fs=160, nperseg=160, axis=-1)
    return (
        np.stack(
            [
                np.log(p[:, :, (f >= lo) & (f < hi)].mean(-1) + 1e-8)
                for lo, hi in [(8, 12), (12, 16), (16, 22), (22, 31)]
            ],
            axis=-1,
        )
        .reshape(len(x), -1)
        .astype("float32")
    )


class Net(nn.Module):
    def __init__(self, name, c, k):
        super().__init__()
        self.name = name
        if name == "DNN":
            self.body = nn.Sequential(
                nn.Linear(c * 4, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, k),
            )
        else:
            self.body = nn.Sequential(
                nn.Conv2d(1, 12, (1, 25), bias=False),
                nn.Conv2d(12, 24, (c, 1), bias=False),
                nn.BatchNorm2d(24),
            )
            self.pool = nn.AvgPool1d(48, 24)
            if name == "CNN-LSTM":
                self.rnn = nn.LSTM(24, 32, batch_first=True)
            self.head = nn.Linear(32 if name == "CNN-LSTM" else 24, k)

    def forward(self, x):
        if self.name == "DNN":
            return self.body(x)
        x = self.pool(self.body(x[:, None]).squeeze(2).square()).clamp_min(1e-6).log()
        if self.name == "CNN-LSTM":
            x = self.rnn(x.transpose(1, 2))[0][:, -1]
        else:
            x = x.mean(-1)
        return self.head(x)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "report.json").read_text())
    path = folder / meta["file"]
    if checksum(path) != meta["sha256"]:
        raise ValueError("Model checksum mismatch")
    if meta["name"] == "MiniRocket":
        return joblib.load(path), meta
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if meta.get("representation") == "motor-bands-v2":
        from packages.optimized import TemporalNet

        hp = meta["selected"]
        model = TemporalNet(
            meta["name"],
            len(meta["classes"]),
            hp["width"],
            hp["dropout"],
            saved["mean"].shape[-1],
        )
    else:
        model = Net(
            meta["name"], len(meta["preprocess"]["channels"]), len(meta["classes"])
        )
    model.load_state_dict(saved["weights"])
    model.eval()
    return (model, saved["mean"], saved["std"]), meta


def scores(model, name, x):
    if name == "MiniRocket":
        s = model.decision_function(x)
        return np.column_stack([-s, s]) if s.ndim == 1 else s
    net, mean, std = model
    from packages.optimized import TemporalNet, neural_scores

    if isinstance(net, TemporalNet):
        return neural_scores(model, x)
    with torch.inference_mode():
        z = torch.from_numpy(features(x) if name == "DNN" else x)
        return net((z - mean) / std).numpy()
