"""Fashion-MNIST-C testbed: real 28x28 images (Xiao et al., 2017) with seen / unseen corruption families.

Data files are the four official idx files from github.com/zalandoresearch/fashion-mnist (data/fashion/).
Set FMNIST_DIR to the folder that holds them (default: ./data/fashion).
"""
import gzip
import os
import time
import pickle
import numpy as np
from scipy import ndimage

from . import models as M

SEEN = ["gauss_noise", "gauss_blur", "contrast", "pixel_dropout"]
UNSEEN = ["occlusion", "motion_blur", "salt_pepper", "quantize"]
SEV = {
    "gauss_noise": [0.08, 0.15, 0.25, 0.35, 0.50],
    "gauss_blur": [0.6, 1.0, 1.5, 2.0, 2.5],
    "contrast": [0.60, 0.45, 0.30, 0.20, 0.12],
    "pixel_dropout": [0.10, 0.20, 0.30, 0.45, 0.60],
    "occlusion": [6, 9, 12, 15, 18],
    "motion_blur": [3, 5, 7, 9, 11],
    "salt_pepper": [0.05, 0.10, 0.20, 0.30, 0.40],
    "quantize": [8, 5, 4, 3, 2],
}
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def load(dirname=None):
    d = dirname or os.environ.get("FMNIST_DIR", "data/fashion")

    def rd(f, off):
        with gzip.open(os.path.join(d, f), "rb") as fh:
            return np.frombuffer(fh.read(), np.uint8, offset=off)
    Xtr = rd(FILES[0], 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
    ytr = rd(FILES[1], 8).astype(int)
    Xte = rd(FILES[2], 16).reshape(-1, 28, 28).astype(np.float32) / 255.0
    yte = rd(FILES[3], 8).astype(int)
    return Xtr, ytr, Xte, yte


def mixture(name):
    if name in ("M0", "TRAIN_SEEN"):
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / 4) for k in SEEN]
    if name == "S_severe":
        return [("clean", [0], 0.1)] + [(k, [4, 5], 0.9 / 4) for k in SEEN]
    if name == "S_unseen":
        return [("clean", [0], 0.4)] + [(k, [1, 2, 3, 4, 5], 0.6 / 4) for k in UNSEEN]
    if name == "S_clean":
        return [("clean", [0], 1.0)]
    raise ValueError(name)


def shift(X, rng):
    """random integer translation by up to 1 pixel (vectorised over a batch)."""
    out = np.empty_like(X)
    dx = rng.integers(-1, 2, len(X)); dy = rng.integers(-1, 2, len(X))
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            m = (dy == a) & (dx == b)
            if m.any():
                out[m] = np.roll(np.roll(X[m], a, axis=1), b, axis=2)
    return out


def corrupt_batch(X, kind, sev, rng):
    if kind == "clean":
        return X
    p = SEV[kind][sev - 1]; X = X.copy(); n = len(X)
    if kind == "gauss_noise":
        X = X + rng.normal(0, p, X.shape)
    elif kind == "gauss_blur":
        X = ndimage.gaussian_filter(X, (0, p, p))
    elif kind == "contrast":
        m = X.mean((1, 2), keepdims=True); X = (X - m) * p + m
    elif kind == "pixel_dropout":
        X = X * (rng.random(X.shape) > p)
    elif kind == "occlusion":
        r = rng.integers(0, 28 - p + 1, n); c = rng.integers(0, 28 - p + 1, n)
        for i in range(n):
            X[i, r[i]:r[i] + p, c[i]:c[i] + p] = 0.0
    elif kind == "motion_blur":
        X = ndimage.convolve(X, np.ones((1, 1, p)) / p, mode="constant")
    elif kind == "salt_pepper":
        u = rng.random(X.shape); X[u < p / 2] = 0.0; X[(u >= p / 2) & (u < p)] = 1.0
    elif kind == "quantize":
        X = np.round(X * (p - 1)) / (p - 1)
    return np.clip(X, 0, 1)


def sample(Xb, yb, n, mix, rng):
    comps = mixture(mix)
    w = np.array([c[2] for c in comps]); w = w / w.sum()
    idx = rng.integers(0, len(Xb), n)
    comp = rng.choice(len(comps), n, p=w)
    sevs = np.array([int(rng.choice(comps[c][1])) for c in comp])
    X = shift(Xb[idx], rng).astype(np.float64)
    kinds = np.array([comps[c][0] for c in comp], dtype=object)
    for c, (kind, sl, _) in enumerate(comps):
        for s in sl:
            m = (comp == c) & (sevs == s)
            if m.any():
                X[m] = corrupt_batch(X[m], kind, s, rng)
    return X.reshape(n, -1), yb[idx], kinds, sevs


def quality_cues(X):
    """seven vectorised quality cues for square images (same definitions as the 8x8 version)."""
    s = int(round(np.sqrt(X.shape[1]))); im = X.reshape(-1, s, s)
    lap = -4 * im + np.roll(im, 1, 1) + np.roll(im, -1, 1) + np.roll(im, 1, 2) + np.roll(im, -1, 2)
    bl = ndimage.gaussian_filter(im, (0, 0.7, 0.7))
    med = ndimage.median_filter(im, size=(1, 3, 3))
    e = (im ** 2).sum((1, 2)) + 1e-8
    return np.stack([lap.reshape(len(im), -1).var(1), ((im - bl) ** 2).sum((1, 2)) / e,
                     (im < 0.02).mean((1, 2)), (im > 0.98).mean((1, 2)), im.std((1, 2)), im.mean((1, 2)),
                     (np.abs(im - med) > 0.5).mean((1, 2))], axis=1)


class FMBench:
    """Same interface as pipeline.Bench, for Fashion-MNIST-C."""

    name = "fmnist"

    def __init__(self, seed, data, G_list=(1, 2, 3, 4, 6), edge_hidden=32, cloud_hidden=(512, 256), k=3):
        Xtr, ytr, Xte, yte = data
        self.seed = seed; rng = np.random.default_rng(2000 + seed)
        perm = rng.permutation(len(Xtr)); a = int(0.7 * len(Xtr))
        self.trA, self.trB = perm[:a], perm[a:]
        self.Xte, self.yte = Xte, yte
        t0 = time.time()
        XA, yA, _, _ = sample(Xtr[self.trA], ytr[self.trA], 42000, "S_clean", rng)
        XAc, yAc, _, _ = sample(Xtr[self.trA], ytr[self.trA], 42000, "TRAIN_SEEN", rng)
        self.edge = M.EdgeMLP(edge_hidden, seed); self.edge.m.set_params(max_iter=60, early_stopping=True,
                                                                         n_iter_no_change=6)
        self.edge.fit(XA, yA)
        self.cloud = M.CloudEnsemble(cloud_hidden, k, seed)
        for m in self.cloud.ms:
            m.set_params(max_iter=30, n_iter_no_change=5, batch_size=256)
        self.cloud.fit(np.vstack([XA, XAc]), np.r_[yA, yAc])
        self.train_s = time.time() - t0
        self.qfn = quality_cues
        XB, yB, _, _ = sample(Xtr[self.trB], ytr[self.trB], 12000, "TRAIN_SEEN", rng)
        self.drift = M.DriftCue().fit(self.edge.embed(XA[:20000]), yA[:20000])
        PeB, PcB = self.edge.proba(XB), self.cloud.proba(XB)
        eok, cok = PeB.argmax(1) == yB, PcB.argmax(1) == yB
        ZB = self.edge.embed(XB); QB = self.qfn(XB)
        self.heads, self.cuts = {}, {}
        for key, which in M.CUE_SETS.items():
            CB = M.build_cues(XB, PeB, ZB, lambda _X: QB, self.drift, which)
            self.heads[key] = M.DualHeadReliability(32, seed).fit(CB, eok, cok)
            ReB, _ = self.heads[key](CB)
            self.cuts[key] = {G: np.quantile(ReB, np.linspace(0, 1, G + 1)[1:-1]) for G in G_list}
        self.cuts_msp = {G: np.quantile(PeB.max(1), np.linspace(0, 1, G + 1)[1:-1]) for G in G_list}
        Xc, yc, _, _ = sample(Xte, yte, 10000, "S_clean", np.random.default_rng(7))
        self.edge_clean_acc = float((self.edge.proba(Xc).argmax(1) == yc).mean())
        self.cloud_clean_acc = float((self.cloud.proba(Xc).argmax(1) == yc).mean())
        self.n_rel_params = self.heads["full"].n_params()
        self.n_edge_params = sum(w.size for w in self.edge.m.coefs_) + sum(b.size for b in self.edge.m.intercepts_)
        self.n_cloud_params = sum(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_) for m in self.cloud.ms)

    def split_pools(self, rng):
        p = rng.permutation(len(self.Xte)); h = len(p) // 2
        return p[:h], p[h:]

    def draw(self, n, mix, rng, pool=None):
        X, y, k, s = sample(self.Xte[pool], self.yte[pool], n, mix, rng)
        return self.featurize(X, y, k, s)

    # reuse Bench methods
    from .pipeline import Bench as _B
    featurize = _B.featurize
    view = _B.view
    del _B

    def time_overhead(self, n=2000, rng=None):
        rng = rng or np.random.default_rng(0)
        X, y, _, _ = sample(self.Xte, self.yte, n, "M0", rng)
        t0 = time.perf_counter(); Pe = self.edge.proba(X); Z = self.edge.embed(X); t1 = time.perf_counter()
        Cx = M.build_cues(X, Pe, Z, self.qfn, self.drift); self.heads["full"](Cx); t2 = time.perf_counter()
        return dict(edge_ms=1e3 * (t1 - t0) / n, rel_ms=1e3 * (t2 - t1) / n)


def get_bench(seed, data, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f"fmbench_seed{seed}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    b = FMBench(seed, data)
    pickle.dump(b, open(f, "wb"))
    return b
