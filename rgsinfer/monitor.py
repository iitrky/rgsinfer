"""Stratum-conditional (Mondrian) conformal test martingale for label-free shift monitoring.

Score: support-novelty of the on-device cue vector, i.e. the mean distance to its k nearest
neighbours in a reference set drawn from the training-condition mixture (clean + seen corruptions).
p-values: online Mondrian conformal p-values computed within the input's reliability stratum,
against that stratum's calibration scores plus all earlier stream scores of the same stratum.
Betting: Vovk's Simple Jumper martingale. Alarm when the martingale reaches 1/delta_m (Ville).
"""
import bisect
import numpy as np
from sklearn.neighbors import NearestNeighbors


class NoveltyScore:
    def __init__(self, k=10):
        self.k = k

    def fit(self, Zref):
        self.mu, self.sd = Zref.mean(0), Zref.std(0) + 1e-8
        self.nn = NearestNeighbors(n_neighbors=self.k).fit((Zref - self.mu) / self.sd)
        return self

    def __call__(self, Z):
        d, _ = self.nn.kneighbors((Z - self.mu) / self.sd)
        return d.mean(1)


class SimpleJumper:
    """One-sided Simple Jumper betting martingale (after Vovk et al., 2021).
    Betting functions f_e(p) = 1 + e (1/2 - p), e in {0, 1/2, 1}, each integrating to 1 on [0, 1];
    the bets only gain when p-values are small, i.e. when inputs look more novel than calibration data,
    so a drift toward more typical (e.g. cleaner) inputs cannot raise an alarm."""

    def __init__(self, J=0.01, eps=(0.0, 0.5, 1.0)):
        self.J = J; self.C = {e: 1 / len(eps) for e in eps}

    def update(self, p):
        tot = sum(self.C.values()); k = len(self.C)
        for e in self.C:
            self.C[e] = (1 - self.J) * self.C[e] + self.J / k * tot
            self.C[e] *= 1 + e * (0.5 - p)
        return sum(self.C.values())


class MondrianMonitor:
    """Online conformal test martingale; strata=None gives the pooled (non-Mondrian) monitor."""

    def __init__(self, cal_scores, cal_strata, G, delta_m=0.01, rng=None, pooled=False):
        self.pooled = pooled; self.G = 1 if pooled else G
        self.ref = {g: sorted(cal_scores[(cal_strata == g) | pooled].tolist()) for g in range(self.G)}
        self.mart = SimpleJumper(); self.thr = 1 / delta_m
        self.rng = rng or np.random.default_rng(0); self.M = 1.0; self.alarm_t = None; self.t = 0

    def step(self, score, stratum):
        g = 0 if self.pooled else int(stratum)
        r = self.ref[g]; n = len(r)
        lo = bisect.bisect_left(r, score); hi = bisect.bisect_right(r, score)
        greater, equal = n - hi, hi - lo
        p = (greater + self.rng.random() * (equal + 1)) / (n + 1)
        bisect.insort(r, score)
        self.M = self.mart.update(p); self.t += 1
        if self.alarm_t is None and self.M >= self.thr:
            self.alarm_t = self.t
        return p, self.M
