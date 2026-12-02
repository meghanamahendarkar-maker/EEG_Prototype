"""Motor-cortex covariance features with a train-only frequency-specific reference."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

BANDS = [(6.0, 10.0), (10.0, 14.0), (14.0, 22.0), (22.0, 34.0)]
CENTRES = np.array([1, 3, 5, 8, 10, 12, 15, 17, 19])


def local(x):
    ref = x - x.mean(1, keepdims=True)
    return ref[:, CENTRES] - 0.7 * (ref[:, CENTRES - 1] + ref[:, CENTRES + 1]) / 2


def filt(x, band):
    return sosfiltfilt(
        butter(3, band, fs=160, btype="bandpass", output="sos"), x, axis=-1
    ).astype("float32")


def cov(z):
    z = z - z.mean(-1, keepdims=True)
    mat = z @ z.swapaxes(-1, -2) / z.shape[-1]
    scale = np.maximum(np.trace(mat, axis1=-2, axis2=-1) / mat.shape[-1], 1e-6)
    return 0.92 * mat / scale[..., None, None] + 0.08 * np.eye(
        mat.shape[-1], dtype="float32"
    )


def spectral(mat, func):
    w, v = np.linalg.eigh(mat)
    return (v * func(w.clip(1e-6))[..., None, :]) @ v.swapaxes(-1, -2)


def triangle(mat):
    i, j = np.triu_indices(mat.shape[-1])
    return mat[..., i, j]


class CovarianceBank:
    def fit(self, x):
        self.refs = []
        for band in BANDS:
            total = np.zeros((9, 9))
            for i in range(0, len(x), 96):
                total += cov(filt(local(x[i : i + 96, :, :480]), band)).sum(
                    0, dtype="float64"
                )
            self.refs.append(
                spectral(total / len(x), lambda w: w**-0.5).astype("float32")
            )
        return self

    def transform(self, x, shift=0):
        streams = []
        series = []
        for i in range(0, len(x), 64):
            z = local(x[i : i + 64])
            parts = []
            fast = []
            for band, w in zip(BANDS, self.refs):
                v = filt(z[:, :, :480], band)[:, :, shift : shift + 448]
                rest = filt(z[:, :, 480:], band)
                scale = np.log(np.square(rest).mean(-1) + 1e-4)
                rlog = triangle(spectral(w @ cov(rest) @ w, np.log))
                bins = np.log(v.reshape(len(z), 9, 32, 14).__pow__(2).mean(-1) + 1e-4)
                fast.extend(
                    [bins - bins.mean(1, keepdims=True), bins - scale[:, :, None]]
                )
                windows = np.stack(
                    [v[:, :, t : t + 192] for t in [0, 64, 128, 192, 256]], axis=1
                )
                corr = triangle(spectral(w @ cov(windows) @ w, np.log))
                power = np.log(np.square(windows).mean(-1) + 1e-4)
                parts.extend(
                    [
                        corr,
                        corr - rlog[:, None],
                        power - power.mean(-1, keepdims=True),
                        power - scale[:, None],
                    ]
                )
            streams.append(np.concatenate(parts, axis=2))
            series.append(np.concatenate(fast, axis=1))
        return np.concatenate(streams), np.concatenate(series)
