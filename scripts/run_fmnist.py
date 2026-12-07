"""All experiments on the Fashion-MNIST-C testbed (main trials, reliability quality, alpha sweep,
RTT sensitivity, diagnostics). Usage: FMNIST_DIR=... python scripts/run_fmnist.py [trials_per_seed] [cache_dir]"""
import os, sys, time, pickle, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from rgsinfer import fmnist as F
from rgsinfer import calib as C
from rgsinfer.pipeline import run_methods

T = int(sys.argv[1]) if len(sys.argv) > 1 else 40
CACHE = sys.argv[2] if len(sys.argv) > 2 else ".cache"
OUT = sys.argv[3] if len(sys.argv) > 3 else "results"
ALPHA, DELTA, RHO, NCAL, NTEST = 0.05, 0.05, 2.0, 4000, 3000
SCEN = ["M0", "S_severe", "S_unseen", "S_clean"]
data = F.load()


def ece(p, ok, bins=15):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - ok[m].mean())
    return e


res, meta, rel, sweep, rtt, diag = [], [], [], [], [], []
for seed in range(3):
    t0 = time.time(); b = F.get_bench(seed, data, CACHE); oh = b.time_overhead()
    tb = C.Testbed(rel_ms=max(0.2, oh["rel_ms"]))
    meta.append(dict(seed=seed, edge_clean_acc=b.edge_clean_acc, cloud_clean_acc=b.cloud_clean_acc,
                     rel_params=b.n_rel_params, edge_params=b.n_edge_params, cloud_params=b.n_cloud_params,
                     train_s=b.train_s, **oh))
    print("seed", seed, "bench ready", round(time.time() - t0), "s", meta[-1], flush=True)
    for t in range(T):
        rng = np.random.default_rng(seed * 10000 + t); pools = b.split_pools(rng)
        Scal = b.draw(NCAL, "M0", rng, pools[0])
        Sts = [b.draw(NTEST, m, rng, pools[1]) for m in SCEN]
        res.append(run_methods(b, Scal, Sts, ALPHA, DELTA, tb, RHO, rng, which="all"))
        if t % 10 == 0:
            print(" main", seed, t, time.strftime("%H:%M:%S"), flush=True)
    rng = np.random.default_rng(777 + seed); pools = b.split_pools(rng)
    for m in SCEN:
        S = b.draw(5000, m, rng, pools[1])
        row = dict(seed=seed, scen=m, edge_acc=S["e_ok"].mean(), cloud_acc=S["c_ok"].mean())
        for key, sc in [("MSP", S["epmax"]), ("Re_full", S["Re_full"]), ("Re_no_quality", S["Re_no_quality"]),
                        ("Re_no_drift", S["Re_no_drift"]), ("Re_no_uncert", S["Re_no_uncert"])]:
            row["auroc_" + key] = roc_auc_score(~S["e_ok"], -sc); row["ece_" + key] = ece(sc, S["e_ok"])
        row["auroc_cloud_cpmax"] = roc_auc_score(~S["c_ok"], -S["cpmax"])
        row["auroc_cloud_Rc"] = roc_auc_score(~S["c_ok"], -S["Rc_full"])
        row["ece_cloud_cpmax"] = ece(S["cpmax"], S["c_ok"]); row["ece_cloud_Rc"] = ece(S["Rc_full"], S["c_ok"])
        rel.append(row)
    tb = C.Testbed()
    for t in range(8):
        rng = np.random.default_rng(50000 + seed * 100 + t); pools = b.split_pools(rng)
        Scal = b.draw(NCAL, "M0", rng, pools[0])
        Sts = [b.draw(NTEST, m, rng, pools[1]) for m in ["M0", "S_severe"]]
        for a in [0.02, 0.05, 0.10, 0.15, 0.20]:
            r = run_methods(b, Scal, Sts, a, DELTA, tb, RHO, rng, which="main")
            keep = {k: v for k, v in r.items() if k in ("RG-SInfer (ours, G=3)", "Global LTT 3-way (MSP)",
                                                       "SGR cloud-selective", "APS conformal cascade")}
            cf1, _ = C.calibrate_stratified(b.view(Scal, "full", 1), a, DELTA, tb, RHO, rng, 1)
            keep["w/o stratification (G=1)"] = [C.metrics(St, C.route_stratified(b.view(St, "full", 1), cf1), tb, rng, alpha=a) for St in Sts]
            sweep.append(dict(seed=seed, t=t, alpha=a, res=keep))
        a = 0.05
        St_all = {m: b.draw(NTEST, m, rng, pools[1]) for m in ["M0", "S_severe", "S_unseen"]}
        cf3, _ = C.calibrate_stratified(b.view(Scal, "full", 3), a, DELTA, tb, RHO, rng, 3)
        cf1, _ = C.calibrate_stratified(b.view(Scal, "full", 1), a, DELTA, tb, RHO, rng, 1)
        for m, St in St_all.items():
            V3 = b.view(St, "full", 3)
            for lab, act in [("ours", C.route_stratified(V3, cf3)), ("global", C.route_stratified(b.view(St, "full", 1), cf1))]:
                ok = np.where(act == 0, St["e_ok"], np.where(act == 1, St["c_ok"], False)); accm = (act == 0) | (act == 1)
                pred = np.where(act == 0, St["Pe"].argmax(1), St["Pc"].argmax(1))
                strat = {g: ((1 - ok[accm & (V3["stratum"] == g)].mean()) if (accm & (V3["stratum"] == g)).sum() else np.nan,
                             int((accm & (V3["stratum"] == g)).sum())) for g in range(3)}
                cls = [1 - ok[accm & (pred == c)].mean() for c in range(10) if (accm & (pred == c)).sum() >= 20]
                diag.append(dict(seed=seed, t=t, scen=m, method=lab, strat=strat,
                                 max_cls_risk=max(cls) if cls else np.nan, overall=1 - ok[accm].mean() if accm.any() else 0.0))
    for med in [10, 20, 40, 80, 160]:
        tb = C.Testbed(rtt_med_ms=med)
        for t in range(4):
            rng = np.random.default_rng(90000 + seed * 100 + t + med); pools = b.split_pools(rng)
            Scal = b.draw(NCAL, "M0", rng, pools[0]); St = b.draw(NTEST, "M0", rng, pools[1])
            r = run_methods(b, Scal, [St], 0.05, DELTA, tb, RHO, rng, which="main")
            rtt.append(dict(seed=seed, rtt=med, t=t, res={k: v[0] for k, v in r.items() if k in (
                "RG-SInfer (ours, G=3)", "Cloud only", "MSP cascade (0.9)", "Global LTT 3-way (MSP)")}))
    print("seed", seed, "done", time.strftime("%H:%M:%S"), flush=True)
    pickle.dump(dict(trials=res, meta=meta, rel=rel, sweep=sweep, rtt=rtt, diag=diag, T=T, alpha=ALPHA, delta=DELTA,
                     rho=RHO, scen=SCEN), open(os.path.join(OUT, "raw_fmnist.pkl"), "wb"))
print("done")
