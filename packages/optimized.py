"""Version 2 EEG representations. No population statistics are used here."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn

MONTAGE = [
    row + col
    for row in ("FC", "C", "CP")
    for col in ("5", "3", "1", "Z", "2", "4", "6")
]
BANDS = [(4, 8), (8, 12), (12, 18), (18, 26), (26, 38)]
# Each central electrode is contrasted with its two lateral neighbors.
CENTRES = [1, 3, 5, 8, 10, 12, 15, 17, 19]
WINDOWS = [0, 64, 128, 192, 256]
WIDTH = 192


def views(x, shift=0):
    feats = []
    envelopes = []
    for block in np.array_split(x, max(1, (len(x) + 47) // 48)):
        # Preserve common-average and locally referenced motor information.
        ref = block - block.mean(axis=1, keepdims=True)
        central = ref[:, CENTRES]
        lap = central - 0.5 * (
            ref[:, np.array(CENTRES) - 1] + ref[:, np.array(CENTRES) + 1]
        )
        motor = np.concatenate([central, lap], axis=1)
        parts = []
        env = []
        for low, high in BANDS:
            sos = butter(3, [low, high], fs=160, btype="bandpass", output="sos")
            band = sosfiltfilt(sos, motor[:, :, :480], axis=-1).astype("float32")
            baseline_power = None
            if motor.shape[-1] > 480:
                rest = sosfiltfilt(sos, motor[:, :, 480:], axis=-1)
                baseline_power = np.log(np.square(rest).mean(-1).clip(1e-5)).astype(
                    "float32"
                )
            # 28 consecutive power bins for MiniRocket.
            power = np.log(
                1e-4
                + np.square(band[:, :, shift : shift + 448])
                .reshape(len(block), 18, 28, 16)
                .mean(-1)
            )
            env.append(power - power.mean(axis=1, keepdims=True))
            if baseline_power is not None:
                env.append(power - baseline_power[:, :, None])
            windows = []
            for t in WINDOWS:
                seg = band[:, :, t + shift : t + shift + WIDTH]
                cov = seg @ seg.transpose(0, 2, 1) / WIDTH
                var = np.diagonal(cov, axis1=1, axis2=2).clip(1e-5)
                logpower = np.log(var)
                norm = logpower - logpower.mean(axis=1, keepdims=True)
                # Log powers plus bounded pairwise motor-channel correlations.
                sd = np.sqrt(var[:, :9])
                corr = cov[:, :9, :9] / (sd[:, :, None] * sd[:, None, :])
                i, j = np.triu_indices(9, 1)
                values = [norm, logpower.mean(1, keepdims=True), corr[:, i, j]]
                if baseline_power is not None:
                    values.append(logpower - baseline_power)
                windows.append(np.concatenate(values, axis=1))
            parts.append(np.stack(windows, axis=1))
        feats.append(np.concatenate(parts, axis=-1))
        envelopes.append(np.concatenate(env, axis=1))
    return np.concatenate(feats).astype("float32"), np.concatenate(envelopes).astype(
        "float32"
    )


class TemporalNet(nn.Module):
    def __init__(self, name, k, width, drop, features):
        super().__init__()
        self.name = name
        if name == "DNN":
            self.net = nn.Sequential(
                nn.Linear(features * 2, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(width, width // 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(width // 2, k),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv1d(features, width, 1),
                nn.BatchNorm1d(width),
                nn.ELU(),
                nn.Conv1d(width, width, 3, padding=1, groups=width),
                nn.ELU(),
                nn.Dropout(drop),
            )
            if name == "CNN-LSTM":
                self.lstm = nn.LSTM(
                    width, width // 2, batch_first=True, bidirectional=True
                )
            self.head = nn.Sequential(
                nn.LayerNorm(width), nn.Dropout(drop), nn.Linear(width, k)
            )

    def forward(self, x):
        if self.name == "DNN":
            return self.net(torch.cat([x.mean(1), x.std(1)], dim=1))
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        if self.name == "CNN-LSTM":
            z = self.lstm(z)[0]
        return self.head(z.mean(1))


class RocketBundle:
    def __init__(self, rocket, head):
        self.rocket = rocket
        self.head = head

    def transform(self, seq, env):
        return np.concatenate([self.rocket.transform(env), seq.mean(1)], axis=1)

    def decision_function(self, x):
        seq, env = views(x)
        return self.head.decision_function(self.transform(seq, env))


def neural_scores(model, x):
    net, mean, std = model
    seq, _ = views(x)
    with torch.inference_mode():
        return net((torch.from_numpy(seq) - mean) / std).numpy()
