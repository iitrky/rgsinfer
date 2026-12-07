"""Testbed data: Digits-C (vision) and SynHAR-C (synthetic inertial sensing).

Both testbeds produce i.i.d. draws from a *deployment mixture* over
(clean | corruption type, severity) so that calibration and test sets can be
sampled at any size from disjoint pools of base examples.
"""
import numpy as np
from scipy import ndimage
from sklearn.datasets import load_digits

# ----------------------------------------------------------------------------
# Digits-C
# ----------------------------------------------------------------------------
SEEN_IMG = ["gauss_noise", "gauss_blur", "contrast", "pixel_dropout"]
UNSEEN_IMG = ["occlusion", "motion_blur", "salt_pepper", "quantize"]

_SEV = {
    "gauss_noise": [0.08, 0.15, 0.25, 0.35, 0.50],
    "gauss_blur": [0.5, 0.8, 1.1, 1.4, 1.8],
    "contrast": [0.60, 0.45, 0.30, 0.20, 0.12],
    "pixel_dropout": [0.10, 0.20, 0.30, 0.45, 0.60],
    "occlusion": [2, 3, 4, 5, 6],
    "motion_blur": [2, 3, 4, 5, 6],
    "salt_pepper": [0.05, 0.10, 0.20, 0.30, 0.40],
    "quantize": [8, 5, 4, 3, 2],
}


def load_digits_base():
    d = load_digits()
    X = d.images.astype(np.float64) / 16.0  # (N, 8, 8) in [0, 1]
    return X, d.target.astype(int)


def random_affine(img, rng):
    ang = np.deg2rad(rng.uniform(-10, 10))
    sc = rng.uniform(0.9, 1.1)
    c, s = np.cos(ang) / sc, np.sin(ang) / sc
    M = np.array([[c, -s], [s, c]])
    centre = np.array([3.5, 3.5])
    shift = rng.uniform(-0.8, 0.8, size=2)
    off = centre - M @ centre + shift
    return np.clip(ndimage.affine_transform(img, M, offset=off, order=1, mode="constant"), 0, 1)


def corrupt_img(img, kind, sev, rng):
    if kind == "clean":
        return img
    p = _SEV[kind][sev - 1]
    x = img.copy()
    if kind == "gauss_noise":
        x = x + rng.normal(0, p, x.shape)
    elif kind == "gauss_blur":
        x = ndimage.gaussian_filter(x, p)
    elif kind == "contrast":
        m = x.mean()
        x = (x - m) * p + m
    elif kind == "pixel_dropout":
        x = x * (rng.random(x.shape) > p)
    elif kind == "occlusion":
        r, c = rng.integers(0, 8 - p + 1, size=2)
        x[r:r + p, c:c + p] = 0.0
    elif kind == "motion_blur":
        k = np.ones((1, p)) / p
        x = ndimage.convolve(x, k, mode="constant")
    elif kind == "salt_pepper":
        u = rng.random(x.shape)
        x[u < p / 2] = 0.0
        x[(u >= p / 2) & (u < p)] = 1.0
    elif kind == "quantize":
        x = np.round(x * (p - 1)) / (p - 1)
    return np.clip(x, 0, 1)


def mixture(name):
    """Deployment mixtures: list of (kind, severity_list, weight)."""
    if name == "M0":  # calibration / in-distribution deployment
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / len(SEEN_IMG)) for k in SEEN_IMG]
    if name == "S_severe":  # severity / proportion shift among seen corruptions
        return [("clean", [0], 0.1)] + [(k, [4, 5], 0.9 / len(SEEN_IMG)) for k in SEEN_IMG]
    if name == "S_unseen":  # new corruption families
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / len(UNSEEN_IMG)) for k in UNSEEN_IMG]
    if name == "S_clean":
        return [("clean", [0], 1.0)]
    if name == "TRAIN_SEEN":  # used for training the cloud model and reliability heads
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / len(SEEN_IMG)) for k in SEEN_IMG]
    raise ValueError(name)


def sample_digits(Xb, yb, n, mix, rng, affine=True):
    comps = mixture(mix) if isinstance(mix, str) else mix
    w = np.array([c[2] for c in comps]); w = w / w.sum()
    idx = rng.integers(0, len(Xb), size=n)
    comp = rng.choice(len(comps), size=n, p=w)
    X = np.empty((n, 64)); kinds = []; sevs = np.zeros(n, int)
    for i in range(n):
        img = Xb[idx[i]]
        if affine:
            img = random_affine(img, rng)
        kind, sl, _ = comps[comp[i]]
        sev = int(rng.choice(sl))
        X[i] = corrupt_img(img, kind, sev, rng).ravel()
        kinds.append(kind); sevs[i] = sev
    return X, yb[idx], np.array(kinds), sevs


# ----------------------------------------------------------------------------
# SynHAR-C: synthetic 6-class, 6-channel inertial windows (T = 64)
# ----------------------------------------------------------------------------
SEEN_SEN = ["sens_noise", "missing_seg", "bias_drift"]
UNSEEN_SEN = ["channel_dropout", "saturation", "time_warp"]
_T = 64


def _class_params(rng):
    # fixed per-class generative parameters (frequency, amplitude, gravity direction)
    freqs = np.array([0.0, 0.6, 1.0, 1.6, 2.2, 2.8])
    amps = np.array([0.05, 0.25, 0.45, 0.6, 0.9, 1.2])
    grav = rng.normal(0, 1, (6, 3)); grav /= np.linalg.norm(grav, axis=1, keepdims=True)
    return freqs, amps, grav


_HAR_RNG = np.random.default_rng(12345)
_HAR_PARAMS = _class_params(_HAR_RNG)


def gen_har(n, rng):
    freqs, amps, grav = _HAR_PARAMS
    y = rng.integers(0, 6, size=n)
    t = np.arange(_T) / 32.0
    X = np.empty((n, 6, _T))
    for i in range(n):
        c = y[i]
        f = freqs[c] * rng.uniform(0.75, 1.25)          # subject cadence variability
        a = amps[c] * rng.uniform(0.6, 1.4)
        ph = rng.uniform(0, 2 * np.pi, 6)
        g = grav[c] + rng.normal(0, 0.25, 3)             # posture variability
        for ch in range(3):  # accelerometer
            X[i, ch] = g[ch] + a * np.sin(2 * np.pi * f * t + ph[ch]) + 0.3 * a * np.sin(4 * np.pi * f * t + ph[ch])
        for ch in range(3, 6):  # gyroscope
            X[i, ch] = 0.8 * a * np.cos(2 * np.pi * f * t + ph[ch])
        X[i] += rng.normal(0, 0.05, (6, _T))
    return X, y


def corrupt_har(x, kind, sev, rng):
    if kind == "clean":
        return x
    x = x.copy(); s = sev / 5.0
    if kind == "sens_noise":
        x = x + rng.normal(0, 0.1 + 0.5 * s, x.shape)
    elif kind == "missing_seg":
        L = int(_T * (0.1 + 0.5 * s)); st = rng.integers(0, _T - L + 1)
        x[:, st:st + L] = 0.0
    elif kind == "bias_drift":
        ramp = np.linspace(0, 1, _T) * rng.normal(0, 0.4 + 1.2 * s, (6, 1))
        x = x + ramp
    elif kind == "channel_dropout":
        k = 1 + int(round(3 * s)); ch = rng.choice(6, size=min(k, 5), replace=False)
        x[ch] = 0.0
    elif kind == "saturation":
        lim = 1.2 - 0.9 * s
        x = np.clip(x, -lim, lim)
    elif kind == "time_warp":
        r = 1 + (0.15 + 0.5 * s) * rng.choice([-1, 1])
        src = np.clip(np.arange(_T) * r, 0, _T - 1)
        x = np.stack([np.interp(src, np.arange(_T), x[c]) for c in range(6)])
    return x


def har_mixture(name):
    if name in ("M0", "TRAIN_SEEN"):
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / len(SEEN_SEN)) for k in SEEN_SEN]
    if name == "S_severe":
        return [("clean", [0], 0.1)] + [(k, [4, 5], 0.9 / len(SEEN_SEN)) for k in SEEN_SEN]
    if name == "S_unseen":
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / len(UNSEEN_SEN)) for k in UNSEEN_SEN]
    if name == "S_clean":
        return [("clean", [0], 1.0)]
    raise ValueError(name)


def sample_har(n, mix, rng):
    comps = har_mixture(mix)
    w = np.array([c[2] for c in comps]); w = w / w.sum()
    X, y = gen_har(n, rng)
    comp = rng.choice(len(comps), size=n, p=w)
    kinds = []; sevs = np.zeros(n, int)
    for i in range(n):
        kind, sl, _ = comps[comp[i]]; sev = int(rng.choice(sl))
        X[i] = corrupt_har(X[i], kind, sev, rng); kinds.append(kind); sevs[i] = sev
    return X.reshape(n, -1), y, np.array(kinds), sevs
