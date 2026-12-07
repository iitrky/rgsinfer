"""Streaming experiment for the stratum-conditional shift monitor (Section V-H / VII-G).

Each trial: calibrate RG-SInfer (G = 3) on 4,000 draws from M0, then run a stream of N1 draws from
M0 followed by N2 draws from a test scenario. Two monitors watch the stream: the Mondrian
(per-stratum) conformal test martingale and the pooled one. After an alarm the router abstains.
Usage: FMNIST_DIR=... python scripts/run_monitor.py [trials_per_seed] [fm_cache_dir] [out_dir]
"""
import os, sys, time, pickle, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")
from rgsinfer import data as D, fmnist as F, calib as C
from rgsinfer.pipeline import Bench
from rgsinfer.monitor import NoveltyScore, MondrianMonitor

T = int(sys.argv[1]) if len(sys.argv) > 1 else 20
FM_CACHE = sys.argv[2] if len(sys.argv) > 2 else ".cache"
OUT = sys.argv[3] if len(sys.argv) > 3 else "results"
ALPHA, DELTA, RHO, DELTA_M, NCAL, N1, N2, G = 0.05, 0.05, 2.0, 0.01, 4000, 1000, 2000, 3
SCEN = ["M0", "S_severe", "S_clean", "S_unseen"]


def ref_draw(b, name, n, rng, fmdata=None):
    if name == "digits":
        tr = b.base["trB"]; X, y, k, s = D.sample_digits(b.Xb[tr], b.yb[tr], n, "TRAIN_SEEN", rng)
    elif name == "har":
        X, y, k, s = D.sample_har(n, "TRAIN_SEEN", rng)
    else:
        Xtr, ytr = fmdata[0], fmdata[1]
        X, y, k, s = F.sample(Xtr[b.trB], ytr[b.trB], n, "TRAIN_SEEN", rng)
    return b.featurize(X, y, k, s)


def cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a if isinstance(a[k], np.ndarray)}


def run_stream(S, act_base, strata, scores, mon):
    act = act_base.copy(); n = len(act)
    for t in range(n):
        if mon.alarm_t is not None:
            act[t] = 2
        mon.step(scores[t], strata[t])
    return act


def seg_metrics(S, act, a, b):
    m = (act[a:b] == 0) | (act[a:b] == 1)
    ok = np.where(act[a:b] == 0, S["e_ok"][a:b], np.where(act[a:b] == 1, S["c_ok"][a:b], False))
    risk = 1 - ok[m].mean() if m.any() else 0.0
    nerr = int((m & ~ok).sum())
    return dict(risk=float(risk), cov=float(m.mean()), viol=float(risk > ALPHA),
                err_per_1k=1000.0 * nerr / (b - a), n_acc=int(m.sum()))


rows = []
fmdata = None
for name in ["fmnist", "digits", "har"]:
    if name == "fmnist":
        fmdata = F.load()
    for seed in range(3):
        b = F.get_bench(seed, fmdata, FM_CACHE) if name == "fmnist" else Bench(name, seed)
        rng0 = np.random.default_rng(31337 + seed)
        R = ref_draw(b, name, 6000, rng0, fmdata)
        nov = NoveltyScore(10).fit(R["cues"])
        tb = C.Testbed()
        for t in range(T):
            rng = np.random.default_rng(700000 + 1000 * seed + t + 100000 * ["fmnist", "digits", "har"].index(name))
            pools = b.split_pools(rng)
            Scal = b.draw(NCAL, "M0", rng, pools[0] if pools else None)
            Vc = b.view(Scal, "full", G)
            cf, _ = C.calibrate_stratified(Vc, ALPHA, DELTA, tb, RHO, rng, G)
            cal_scores = nov(Scal["cues"])
            for sc in SCEN:
                S1 = b.draw(N1, "M0", rng, pools[1] if pools else None)
                S2 = b.draw(N2, sc, rng, pools[1] if pools else None)
                S = cat(S1, S2); V = b.view(S, "full", G)
                act0 = C.route_stratified(V, cf); scores = nov(S["cues"])
                res = dict(testbed=name, seed=seed, trial=t, scen=sc)
                res["none_post"] = seg_metrics(S, act0, N1, N1 + N2)
                res["none_pre"] = seg_metrics(S, act0, 0, N1)
                for lab, pooled in [("mondrian", False), ("pooled", True)]:
                    mon = MondrianMonitor(cal_scores, Vc["stratum"], G, DELTA_M, np.random.default_rng(rng.integers(1 << 31)), pooled)
                    act = run_stream(S, act0, V["stratum"], scores, mon)
                    res[lab] = dict(alarm_t=mon.alarm_t, pre=seg_metrics(S, act, 0, N1),
                                    post=seg_metrics(S, act, N1, N1 + N2))
                rows.append(res)
            if t % 5 == 0:
                print(name, seed, t, time.strftime("%H:%M:%S"), flush=True)
    pickle.dump(rows, open(os.path.join(OUT, "raw_monitor.pkl"), "wb"))
print("done", len(rows))
