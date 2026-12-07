"""Edge / cloud predictors, on-device reliability cues and the dual-head reliability estimator."""
import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def softmax_stats(P):
    Ps = np.sort(P, axis=1)
    pmax = Ps[:, -1]
    margin = Ps[:, -1] - Ps[:, -2]
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(P.shape[1])
    return pmax, margin, ent


# ----------------------------------------------------------------------------
# Predictors
# ----------------------------------------------------------------------------
class EdgeMLP:
    """Small on-device MLP; exposes its hidden layer as the embedding phi(x)."""

    def __init__(self, hidden=16, seed=0):
        self.m = MLPClassifier((hidden,), max_iter=600, alpha=1e-3, random_state=seed)

    def fit(self, X, y):
        self.m.fit(X, y); return self

    def proba(self, X):
        return self.m.predict_proba(X)

    def embed(self, X):
        return np.maximum(X @ self.m.coefs_[0] + self.m.intercepts_[0], 0)


class EdgeLinear:
    """Logistic regression on summary statistics (sensor edge model)."""

    def __init__(self, featfn, seed=0):
        self.f = featfn; self.sc = StandardScaler()
        self.m = LogisticRegression(max_iter=2000, C=1.0)

    def fit(self, X, y):
        F = self.sc.fit_transform(self.f(X)); self.m.fit(F, y); return self

    def proba(self, X):
        return self.m.predict_proba(self.sc.transform(self.f(X)))

    def embed(self, X):
        return self.sc.transform(self.f(X))


class CloudEnsemble:
    """Large model: ensemble of wide MLPs trained with corruption augmentation."""

    def __init__(self, hidden=(256, 128), k=3, seed=0, featfn=None):
        self.ms = [MLPClassifier(hidden, max_iter=400, alpha=1e-4, random_state=seed + i,
                                 early_stopping=True, n_iter_no_change=15) for i in range(k)]
        self.f = featfn; self.sc = StandardScaler()

    def _F(self, X):
        return X if self.f is None else self.f(X)

    def fit(self, X, y):
        F = self.sc.fit_transform(self._F(X))
        for m in self.ms:
            m.fit(F, y)
        return self

    def proba(self, X):
        F = self.sc.transform(self._F(X))
        return np.mean([m.predict_proba(F) for m in self.ms], axis=0)


# ----------------------------------------------------------------------------
# Reliability cues computed on the device
# ----------------------------------------------------------------------------
def quality_cues_img(X):
    imgs = X.reshape(-1, 8, 8)
    out = np.empty((len(X), 7))
    for i, im in enumerate(imgs):
        lap = ndimage.laplace(im)
        bl = ndimage.gaussian_filter(im, 0.7)
        med = ndimage.median_filter(im, 3)
        e = (im ** 2).sum() + 1e-8
        out[i] = [lap.var(), ((im - bl) ** 2).sum() / e, (im < 0.02).mean(), (im > 0.98).mean(),
                  im.std(), im.mean(), (np.abs(im - med) > 0.5).mean()]
    return out


def har_stats(X):
    x = X.reshape(len(X), 6, -1)
    return np.concatenate([x.mean(2), x.std(2), x.min(2), x.max(2)], axis=1)


def har_cloud_feats(X):
    x = X.reshape(len(X), 6, -1)
    ds = x[:, :, ::2].reshape(len(X), -1)
    spec = np.abs(np.fft.rfft(x - x.mean(2, keepdims=True), axis=2))[:, :, 1:12].reshape(len(X), -1)
    return np.concatenate([ds, har_stats(X), spec], axis=1)


def quality_cues_har(X):
    x = X.reshape(len(X), 6, -1)
    T = x.shape[2]
    zeros = (np.abs(x) < 1e-9).mean((1, 2))
    chan_dead = (x.std(2) < 1e-6).mean(1)
    d = np.diff(x, axis=2)
    hf = (d ** 2).sum((1, 2)) / ((x - x.mean(2, keepdims=True)) ** 2).sum((1, 2)).clip(1e-8)
    t = np.linspace(-1, 1, T)
    slope = np.abs((x * t).sum(2) / (t ** 2).sum()).mean(1)
    mx = np.abs(x).max(2, keepdims=True)
    clip = (np.abs(np.abs(x) - mx) < 1e-9).mean((1, 2))
    return np.stack([zeros, chan_dead, hf, slope, clip, x.std((1, 2))], axis=1)


class DriftCue:
    """Class-conditional Mahalanobis distance of the edge embedding (shared covariance)."""

    def fit(self, Z, y):
        self.classes = np.unique(y)
        self.mu = np.stack([Z[y == c].mean(0) for c in self.classes])
        R = Z - self.mu[np.searchsorted(self.classes, y)]
        cov = np.cov(R.T) + 1e-3 * np.eye(Z.shape[1])
        self.P = np.linalg.inv(cov)
        return self

    def __call__(self, Z):
        D = np.stack([np.einsum("ij,jk,ik->i", Z - m, self.P, Z - m) for m in self.mu], axis=1)
        return np.sqrt(np.clip(D.min(1), 0, None))


CUE_SETS = {
    "full": ["Q", "U", "D"],
    "no_quality": ["U", "D"],
    "no_drift": ["Q", "U"],
    "no_uncert": ["Q", "D"],
}


def build_cues(X, P_edge, Z, qfn, drift, which=("Q", "U", "D")):
    parts = []
    if "Q" in which:
        parts.append(qfn(X))
    if "U" in which:
        pm, mg, en = softmax_stats(P_edge)
        parts.append(np.stack([pm, mg, en], 1))
    if "D" in which:
        parts.append(np.log1p(drift(Z))[:, None])
    return np.concatenate(parts, axis=1)


class DualHeadReliability:
    """Two lightweight heads computed on device:
    R_e(x) ~ P(edge prediction correct | cues), R_c(x) ~ P(cloud prediction correct | cues)."""

    def __init__(self, hidden=32, seed=0):
        self.sc = StandardScaler()
        self.he = MLPClassifier((hidden,), max_iter=800, alpha=1e-3, random_state=seed)
        self.hc = MLPClassifier((hidden,), max_iter=800, alpha=1e-3, random_state=seed + 1)

    def fit(self, C, edge_ok, cloud_ok):
        F = self.sc.fit_transform(C)
        self.he.fit(F, edge_ok.astype(int)); self.hc.fit(F, cloud_ok.astype(int))
        return self

    def __call__(self, C):
        F = self.sc.transform(C)
        return self.he.predict_proba(F)[:, 1], self.hc.predict_proba(F)[:, 1]

    def n_params(self):
        n = 0
        for h in (self.he, self.hc):
            n += sum(w.size for w in h.coefs_) + sum(b.size for b in h.intercepts_)
        return n
