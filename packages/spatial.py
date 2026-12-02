"""Training-only filter-bank common spatial patterns for short EEG epochs."""

import numpy as np
from scipy.linalg import eigh, helmert
from scipy.signal import butter, sosfiltfilt

BANDS = [(0.6, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 30.0)]


def filtered(x, band):
    h = helmert(x.shape[1]).astype("float32")
    # A common-average spatial subspace with the rank-deficient direction removed.
    z = h @ x
    sos = butter(3, band, fs=160, btype="bandpass", output="sos")
    return sosfiltfilt(sos, z, axis=-1).astype("float32")


class SpatialBank:
    def fit(self, x, y):
        self.filters = []
        for band in BANDS:
            sums = [0.0 for _ in np.unique(y)]
            for i in range(0, len(y), 48):
                v = filtered(x[i : i + 48, :, :480], band)
                cov = v @ v.transpose(0, 2, 1)
                cov /= np.trace(cov, axis1=1, axis2=2)[:, None, None].clip(1e-7)
                tags = y[i : i + 48]
                for c in range(len(sums)):
                    sums[c] += cov[tags == c].sum(0, dtype="float64")
            means = [s / np.sum(y == c) for c, s in enumerate(sums)]
            total = np.mean(means, axis=0)
            ref = total * 0.92 + np.eye(len(total)) * 0.08 * np.trace(total) / len(
                total
            )
            vectors = []
            for c in range(1 if len(means) == 2 else len(means)):
                _, vec = eigh(means[c], ref)
                vectors.extend(vec[:, [0, 1, -2, -1]].T)
            self.filters.append(np.asarray(vectors, dtype="float32"))
        return self

    def transform(self, x, shift=0):
        sequence = []
        rocket = []
        for i in range(0, len(x), 48):
            batch = x[i : i + 48]
            parts = []
            for band, w in zip(BANDS, self.filters):
                v = w @ filtered(batch[:, :, :480], band)
                rest = w @ filtered(batch[:, :, 480:], band)
                scale = np.sqrt(np.square(rest).mean(-1, keepdims=True) + 1e-4)
                normalized = np.clip(v / scale, -12.0, 12.0)
                bins = normalized[:, :, shift : shift + 448].reshape(
                    len(batch), len(w), 32, 14
                )
                power = np.log(np.square(bins).mean(-1) + 0.01)
                parts.extend([power, bins.mean(-1)])
            features = np.concatenate(parts, axis=1)
            rocket.append(features)
            chunk = features.reshape(len(batch), features.shape[1], 8, 4)
            sequence.append(
                np.concatenate([chunk.mean(-1), chunk.std(-1)], axis=1).transpose(
                    0, 2, 1
                )
            )
        return np.concatenate(sequence), np.concatenate(rocket)
