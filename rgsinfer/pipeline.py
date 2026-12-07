"""Builds a testbed (trained edge/cloud/reliability models) and the routing methods compared in the paper."""
import time
import numpy as np
from scipy.stats import binom

from . import data as D
from . import models as M
from . import calib as C


class Bench:
    """Trained components for one testbed and one model seed."""

    def __init__(self, name, seed, G_list=(1, 2, 3, 4, 6)):
        self.name, self.seed = name, seed
        rng = np.random.default_rng(1000 + seed)
        if name == "digits":
            Xb, yb = D.load_digits_base()
            perm = rng.permutation(len(Xb)); n = len(Xb)
            a, b = int(0.35 * n), int(0.50 * n)
            self.base = dict(trA=perm[:a], trB=perm[a:b], pool=perm[b:])
            self.Xb, self.yb = Xb, yb
            XA_clean, yA, _, _ = D.sample_digits(Xb[perm[:a]], yb[perm[:a]], 6000, "S_clean", rng)
            XA_aug, yA2, _, _ = D.sample_digits(Xb[perm[:a]], yb[perm[:a]], 9000, "TRAIN_SEEN", rng)
            self.edge = M.EdgeMLP(16, seed).fit(XA_clean, yA)
            self.cloud = M.CloudEnsemble((256, 128), 3, seed).fit(np.vstack([XA_clean, XA_aug]), np.r_[yA, yA2])
            self.qfn = M.quality_cues_img
            XB, yB, _, _ = D.sample_digits(Xb[perm[a:b]], yb[perm[a:b]], 6000, "TRAIN_SEEN", rng)
        else:
            XA_clean, yA, _, _ = D.sample_har(4000, "S_clean", rng)
            XA_aug, yA2, _, _ = D.sample_har(6000, "TRAIN_SEEN", rng)
            self.edge = M.EdgeLinear(M.har_stats, seed).fit(XA_clean, yA)
            self.cloud = M.CloudEnsemble((256, 128), 3, seed, featfn=M.har_cloud_feats).fit(
                np.vstack([XA_clean, XA_aug]), np.r_[yA, yA2])
            self.qfn = M.quality_cues_har
            XB, yB, _, _ = D.sample_har(6000, "TRAIN_SEEN", rng)
        # drift cue fitted on clean training embeddings of the edge model
        self.drift = M.DriftCue().fit(self.edge.embed(XA_clean), yA)
        # reliability heads (trained on held-out split B, seen corruptions only)
        PeB, PcB = self.edge.proba(XB), self.cloud.proba(XB)
        eok, cok = PeB.argmax(1) == yB, PcB.argmax(1) == yB
        ZB = self.edge.embed(XB)
        self.heads = {}
        for key, which in M.CUE_SETS.items():
            CB = M.build_cues(XB, PeB, ZB, self.qfn, self.drift, which)
            self.heads[key] = M.DualHeadReliability(32, seed).fit(CB, eok, cok)
        QB = self.qfn(XB); self.cuts = {}
        for key, which in M.CUE_SETS.items():
            ReB, _ = self.heads[key](M.build_cues(XB, PeB, ZB, lambda _X: QB, self.drift, which))
            self.cuts[key] = {G: np.quantile(ReB, np.linspace(0, 1, G + 1)[1:-1]) for G in G_list}
        self.cuts_msp = {G: np.quantile(PeB.max(1), np.linspace(0, 1, G + 1)[1:-1]) for G in G_list}
        self.edge_clean_acc = float(np.mean(self.edge.proba(XA_clean).argmax(1) == yA))
        self.n_rel_params = self.heads["full"].n_params()

    # ------------------------------------------------------------------
    def split_pools(self, rng):
        if self.name != "digits":
            return None
        p = rng.permutation(self.base["pool"]); h = len(p) // 2
        return p[:h], p[h:]

    def draw(self, n, mix, rng, pool=None):
        if self.name == "digits":
            X, y, k, s = D.sample_digits(self.Xb[pool], self.yb[pool], n, mix, rng)
        else:
            X, y, k, s = D.sample_har(n, mix, rng)
        return self.featurize(X, y, k, s)

    def featurize(self, X, y, kinds=None, sevs=None):
        Pe, Pc = self.edge.proba(X), self.cloud.proba(X)
        Z = self.edge.embed(X)
        S = dict(y=y, e_ok=Pe.argmax(1) == y, c_ok=Pc.argmax(1) == y,
                 epmax=Pe.max(1), cpmax=Pc.max(1), Pe=Pe, Pc=Pc)
        Qx = self.qfn(X); qfn = lambda _X: Qx
        for key, which in M.CUE_SETS.items():
            Cx = M.build_cues(X, Pe, Z, qfn, self.drift, which)
            S["Re_" + key], S["Rc_" + key] = self.heads[key](Cx)
            if key == "full":
                S["cues"] = Cx
        if kinds is not None:
            S["kind"], S["sev"] = kinds, sevs
        return S

    def view(self, S, cue="full", G=3):
        """Return the dict used by the router: Re, Rc, stratum, etc."""
        V = dict(e_ok=S["e_ok"], c_ok=S["c_ok"], cpmax=S["cpmax"], epmax=S["epmax"])
        if cue == "msp":
            V["Re"], V["Rc"] = S["epmax"], S["epmax"]
            V["stratum"] = np.searchsorted(self.cuts_msp[G], S["epmax"]) if G > 1 else np.zeros(len(S["y"]), int)
        else:
            V["Re"], V["Rc"] = S["Re_" + cue], S["Rc_" + cue]
            V["stratum"] = (np.searchsorted(self.cuts[cue][G], S["Re_" + cue]) if G > 1
                            else np.zeros(len(S["y"]), int))
        return V

    def time_overhead(self, n=2000, rng=None):
        """Wall-clock cost of cue extraction + reliability heads on this CPU (ms / sample)."""
        rng = rng or np.random.default_rng(0)
        if self.name == "digits":
            X, y, _, _ = D.sample_digits(self.Xb, self.yb, n, "M0", rng)
        else:
            X, y, _, _ = D.sample_har(n, "M0", rng)
        t0 = time.perf_counter(); Pe = self.edge.proba(X); Z = self.edge.embed(X); t1 = time.perf_counter()
        Cx = M.build_cues(X, Pe, Z, self.qfn, self.drift); self.heads["full"](Cx); t2 = time.perf_counter()
        return dict(edge_ms=1e3 * (t1 - t0) / n, rel_ms=1e3 * (t2 - t1) / n)


# ----------------------------------------------------------------------------
# Baselines (each returns an action vector on the test view)
# ----------------------------------------------------------------------------
def fst_1d(scores_ok, thr_grid, alpha, delta):
    """Fixed-sequence test over a 1-D threshold grid ordered from strict to lax.
    scores_ok: (score, ok) for calibration. Returns the laxest certified threshold or None."""
    s, ok = scores_ok; best = None
    for t in thr_grid:
        m = s >= t; n = m.sum()
        if n == 0:
            continue
        if binom.cdf((m & ~ok).sum(), n, alpha) <= delta:
            best = t
        else:
            break
    return best


T1D = np.r_[np.round(np.arange(0.999, 0.0, -0.001), 3)]


def aps_qhat(P, y, alpha):
    order = np.argsort(-P, 1); Ps = np.take_along_axis(P, order, 1); cs = np.cumsum(Ps, 1)
    rank = np.argmax(order == y[:, None], 1)
    sc = cs[np.arange(len(y)), rank]
    n = len(y); q = np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    return q


def aps_size(P, q):
    Ps = -np.sort(-P, 1); cs = np.cumsum(Ps, 1)
    return (cs < q).sum(1) + 1


def run_methods(bench, Scal, Stest_list, alpha, delta, tb, rho, rng, which="all"):
    """Calibrate every method on Scal and evaluate it on each test set. Returns {method: [metrics per test]}."""
    out = {}

    def ev(name, actions_fn, cloud_only=False):
        out[name] = [C.metrics(St, actions_fn(St), tb, rng, cloud_only=cloud_only, alpha=alpha) for St in Stest_list]

    vfull = lambda S, G=3, cue="full": bench.view(S, cue, G)
    main = which in ("all", "main")
    if main:
        ev("Edge only", lambda S: np.zeros(len(S["y"]), int))
        ev("Cloud only", lambda S: np.ones(len(S["y"]), int), cloud_only=True)
        ev("MSP cascade (0.9)", lambda S: np.where(S["epmax"] >= 0.9, 0, 1))
        ev("Learned router (0.5)", lambda S: np.where(S["Re_full"] >= 0.5, 0, 1))
        # SGR-style selective edge (abstain otherwise)
        t = fst_1d((Scal["epmax"], Scal["e_ok"]), T1D, alpha, delta)
        ev("SGR edge-selective", lambda S, t=t: np.where((t is not None) & (S["epmax"] >= (t or 2)), 0, 2))
        t = fst_1d((Scal["cpmax"], Scal["c_ok"]), T1D, alpha, delta)
        ev("SGR cloud-selective", lambda S, t=t: np.where((t is not None) & (S["cpmax"] >= (t or 2)), 1, 3),
           cloud_only=True)
        # CALM-style LTT two-way cascade on edge confidence; cloud answer always accepted.
        # Risk of the cascade at exit threshold t (edge if epmax>=t else cloud).
        best = None
        for tt in T1D:
            a = np.where(Scal["epmax"] >= tt, 0, 1); ok = np.where(a == 0, Scal["e_ok"], Scal["c_ok"])
            if binom.cdf((~ok).sum(), len(ok), alpha) <= delta:
                best = tt
            else:
                break
        ev("LTT 2-way cascade (CALM-style)", lambda S, b=best: np.where(S["epmax"] >= (b if b is not None else 2), 0, 1))
        # APS conformal cascade: singleton edge set -> edge; singleton cloud set -> cloud; else abstain
        qe = aps_qhat(Scal["Pe"], Scal["y"], alpha); qc = aps_qhat(Scal["Pc"], Scal["y"], alpha)
        ev("APS conformal cascade", lambda S: np.where(aps_size(S["Pe"], qe) == 1, 0,
                                                       np.where(aps_size(S["Pc"], qc) == 1, 1, 3)))
        # global (marginal) LTT three-way cascade on MSP scores
        Vc = bench.view(Scal, "msp", 1); cfg, _ = C.calibrate_ltt(Vc, np.arange(len(Vc["Re"])), alpha, delta, tb, rho, rng)
        ev("Global LTT 3-way (MSP)", lambda S, c=cfg: C.route(bench.view(S, "msp", 1), c) if c else np.full(len(S["y"]), 2))
        # Proposed: reliability-gated, stratum-conditional
        cf_ours, _ = C.calibrate_stratified(vfull(Scal), alpha, delta, tb, rho, rng, 3)
        ev("RG-SInfer (ours, G=3)", lambda S, c=cf_ours: C.route_stratified(vfull(S), c))
    if which in ("all", "ablation"):
        out["Full RG-SInfer"] = out["RG-SInfer (ours, G=3)"]
        cf, _ = C.calibrate_stratified(vfull(Scal, 1), alpha, delta, tb, rho, rng, 1)
        ev("w/o stratification (G=1)", lambda S, c=cf: C.route_stratified(vfull(S, 1), c))
        out["G=1"] = out["w/o stratification (G=1)"]; out["G=3"] = out["RG-SInfer (ours, G=3)"]
        for cue, lab in [("msp", "w/o reliability (MSP)"), ("no_quality", "w/o quality cue"),
                         ("no_drift", "w/o drift cue"), ("no_uncert", "w/o uncertainty cue")]:
            cf, _ = C.calibrate_stratified(vfull(Scal, 3, cue), alpha, delta, tb, rho, rng, 3)
            ev(lab, lambda S, c=cf, cue=cue: C.route_stratified(vfull(S, 3, cue), c))
        cfgs = C.all_cfgs()
        r_nopre = cfgs[:, 1] == 0.0
        r_nopost = cfgs[:, 2] == 0.0
        cf, _ = C.calibrate_stratified(vfull(Scal), alpha, delta, tb, rho, rng, 3, restrict=r_nopre)
        ev("w/o pre-cloud abstain", lambda S, c=cf: C.route_stratified(vfull(S), c))
        cf, _ = C.calibrate_stratified(vfull(Scal), alpha, delta, tb, rho, rng, 3, restrict=r_nopost)
        ev("w/o post-cloud abstain", lambda S, c=cf: C.route_stratified(vfull(S), c))
        r2 = r_nopre & r_nopost
        cf, _ = C.calibrate_stratified(vfull(Scal), alpha, delta, tb, rho, rng, 3, restrict=r2)
        # two-way: strata that cannot be certified are sent to the cloud (no abstention exists)
        def two_way(S, c=cf):
            V = vfull(S); a = np.ones(len(S["y"]), int)
            for g, cc in c.items():
                m = V["stratum"] == g
                if cc is not None:
                    a[m] = np.where(V["Re"][m] >= cc[0], 0, 1)
            return a
        ev("w/o abstention (2-way)", two_way)
        cf, _ = C.calibrate_stratified(vfull(Scal), alpha, delta, tb, rho, rng, 3, mode="bonferroni")
        ev("Bonferroni instead of Pareto FST", lambda S, c=cf: C.route_stratified(vfull(S), c))
    if which in ("all", "G"):
        for G in (2, 4, 6):
            cf, _ = C.calibrate_stratified(vfull(Scal, G), alpha, delta, tb, rho, rng, G)
            ev(f"G={G}", lambda S, c=cf, G=G: C.route_stratified(vfull(S, G), c))
    return out
