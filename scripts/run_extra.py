"""Supplementary experiments: reliability-estimator quality, risk-coverage sweep over alpha,
network-RTT sensitivity and per-stratum / per-class risk diagnostics."""
import sys, pickle, warnings
import numpy as np
sys.path.insert(0, '.')
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from rgsinfer.pipeline import Bench, run_methods
from rgsinfer import calib as C

SCEN = ["M0", "S_severe", "S_unseen", "S_clean"]
DELTA, RHO = 0.05, 2.0


def ece(p, ok, bins=15):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - ok[m].mean())
    return e


out = {}
for name in ["digits", "har"]:
    rel, sweep, rtt, diag = [], [], [], []
    for seed in range(3):
        b = Bench(name, seed)
        rng = np.random.default_rng(777 + seed)
        pools = b.split_pools(rng)
        # 1) reliability quality
        for m in SCEN:
            S = b.draw(5000, m, rng, pools[1] if pools else None)
            row = dict(seed=seed, scen=m, edge_acc=S["e_ok"].mean(), cloud_acc=S["c_ok"].mean())
            for key, sc in [("MSP", S["epmax"]), ("Re_full", S["Re_full"]), ("Re_no_quality", S["Re_no_quality"]),
                            ("Re_no_drift", S["Re_no_drift"]), ("Re_no_uncert", S["Re_no_uncert"])]:
                row["auroc_" + key] = roc_auc_score(~S["e_ok"], -sc)
                row["ece_" + key] = ece(sc, S["e_ok"])
            row["auroc_cloud_cpmax"] = roc_auc_score(~S["c_ok"], -S["cpmax"])
            row["auroc_cloud_Rc"] = roc_auc_score(~S["c_ok"], -S["Rc_full"])
            row["ece_cloud_cpmax"] = ece(S["cpmax"], S["c_ok"]); row["ece_cloud_Rc"] = ece(S["Rc_full"], S["c_ok"])
            rel.append(row)
        # 2) alpha sweep and 4) diagnostics
        tb = C.Testbed()
        for t in range(8):
            rng = np.random.default_rng(50000 + seed * 100 + t); pools = b.split_pools(rng)
            Scal = b.draw(4000, "M0", rng, pools[0] if pools else None)
            Sts = [b.draw(3000, m, rng, pools[1] if pools else None) for m in ["M0", "S_severe"]]
            for a in [0.02, 0.05, 0.10, 0.15, 0.20]:
                res = run_methods(b, Scal, Sts, a, DELTA, tb, RHO, rng, which="main")
                keep = {k: v for k, v in res.items() if k in ("RG-SInfer (ours, G=3)", "Global LTT 3-way (MSP)",
                                                             "SGR cloud-selective", "APS conformal cascade")}
                cf1, _ = C.calibrate_stratified(b.view(Scal, "full", 1), a, DELTA, tb, RHO, rng, 1)
                keep["w/o stratification (G=1)"] = [C.metrics(St, C.route_stratified(b.view(St, "full", 1), cf1), tb, rng, alpha=a) for St in Sts]
                sweep.append(dict(seed=seed, t=t, alpha=a, res=keep))
            # diagnostics at alpha = 0.05: risk inside the lowest-reliability stratum and per predicted class
            a = 0.05
            St_all = {m: b.draw(3000, m, rng, pools[1] if pools else None) for m in ["M0", "S_severe", "S_unseen"]}
            cf3, _ = C.calibrate_stratified(b.view(Scal, "full", 3), a, DELTA, tb, RHO, rng, 3)
            cf1, _ = C.calibrate_stratified(b.view(Scal, "full", 1), a, DELTA, tb, RHO, rng, 1)
            for m, St in St_all.items():
                V3 = b.view(St, "full", 3)
                for lab, act in [("ours", C.route_stratified(V3, cf3)),
                                 ("global", C.route_stratified(b.view(St, "full", 1), cf1))]:
                    ok = np.where(act == 0, St["e_ok"], np.where(act == 1, St["c_ok"], False))
                    accm = (act == 0) | (act == 1)
                    pred = np.where(act == 0, St["Pe"].argmax(1), St["Pc"].argmax(1))
                    strat_risk = {}
                    for g in range(3):
                        mm = accm & (V3["stratum"] == g)
                        strat_risk[g] = (1 - ok[mm].mean(), int(mm.sum())) if mm.sum() else (np.nan, 0)
                    cls_risk = []
                    for c in range(int(St["y"].max()) + 1):
                        mm = accm & (pred == c)
                        if mm.sum() >= 20:
                            cls_risk.append(1 - ok[mm].mean())
                    diag.append(dict(seed=seed, t=t, scen=m, method=lab, strat=strat_risk,
                                     max_cls_risk=max(cls_risk) if cls_risk else np.nan,
                                     overall=1 - ok[accm].mean() if accm.any() else 0.0))
        # 3) RTT sensitivity
        for med in [10, 20, 40, 80, 160]:
            tb = C.Testbed(rtt_med_ms=med)
            for t in range(4):
                rng = np.random.default_rng(90000 + seed * 100 + t + med); pools = b.split_pools(rng)
                Scal = b.draw(4000, "M0", rng, pools[0] if pools else None)
                St = b.draw(3000, "M0", rng, pools[1] if pools else None)
                res = run_methods(b, Scal, [St], 0.05, DELTA, tb, RHO, rng, which="main")
                rtt.append(dict(seed=seed, rtt=med, t=t, res={k: v[0] for k, v in res.items()
                                                           if k in ("RG-SInfer (ours, G=3)", "Cloud only",
                                                                    "MSP cascade (0.9)", "Global LTT 3-way (MSP)")}))
        print(name, seed, "done", flush=True)
    out[name] = dict(rel=rel, sweep=sweep, rtt=rtt, diag=diag)
pickle.dump(out, open("results/extra.pkl", "wb"))
print("done")
