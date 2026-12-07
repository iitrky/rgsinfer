"""Aggregate raw results into tables (markdown + JSON) and paper figures."""
import sys, json, pickle
import numpy as np

import os
RES = os.environ.get("RES_DIR", "results"); FIG = os.environ.get("FIG_DIR", "figures")
RAW = os.environ.get("RAW_DIR", RES)
R = pickle.load(open(os.path.join(RAW, "raw_alpha0.05.pkl"), "rb"))
X = pickle.load(open(os.path.join(RAW, "extra.pkl"), "rb"))
TBS = ["digits", "har"]
_fm = os.environ.get("FM_RAW", os.path.join(RAW, "raw_fmnist.pkl"))
if os.path.exists(_fm):
    FMR = pickle.load(open(_fm, "rb"))
    R["results"]["fmnist"] = dict(trials=FMR["trials"], meta=FMR["meta"])
    X["fmnist"] = {k: FMR[k] for k in ("rel", "sweep", "rtt", "diag")}
    TBS = ["fmnist", "digits", "har"]
A = R["alpha"]; SC = R["scen"]
SCN = {"M0": "In-dist. (M0)", "S_severe": "Severity shift", "S_unseen": "Unseen corruptions", "S_clean": "Clean only"}
TB = {"digits": "Digits-C", "har": "SynHAR-C", "fmnist": "Fashion-MNIST-C"}
OUT = {}


def agg(trials, method, si, key):
    v = np.array([t[method][si][key] for t in trials])
    return v.mean(), v.std(), len(v)


def ci_viol(trials, method, si):
    v = np.array([t[method][si]["violate"] for t in trials]); n = len(v); p = v.mean()
    # Wilson 95% upper bound
    z = 1.96; up = (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return p, up


MAIN = ["Edge only", "Cloud only", "MSP cascade (0.9)", "Learned router (0.5)", "SGR edge-selective",
        "SGR cloud-selective", "LTT 2-way cascade (CALM-style)", "APS conformal cascade",
        "Global LTT 3-way (MSP)", "w/o stratification (G=1)", "RG-SInfer (ours, G=3)"]
ABL = ["Full RG-SInfer", "w/o stratification (G=1)", "w/o reliability (MSP)", "w/o quality cue", "w/o drift cue",
       "w/o uncertainty cue", "w/o pre-cloud abstain", "w/o post-cloud abstain", "w/o abstention (2-way)",
       "Bonferroni instead of Pareto FST"]
GS = ["G=1", "G=2", "G=3", "G=4", "G=6"]

lines = []
for tb in TBS:
    tr = R["results"][tb]["trials"]; meta = R["results"][tb]["meta"]
    OUT[tb] = {"meta": meta, "n_trials": len(tr)}
    lines.append(f"\n### {TB[tb]}  ({len(tr)} trials)  meta: " + json.dumps({k: float(np.mean([m[k] for m in meta])) for k in meta[0] if k != "seed"}))
    for group, names in [("MAIN", MAIN), ("ABL", ABL), ("G", GS)]:
        for si, sc in enumerate(SC):
            lines.append(f"\n[{group}] {TB[tb]} / {SCN[sc]}")
            lines.append("method | risk% | viol% (95%UB) | cov% | edge% | abst% | sysacc% | lat ms | p95 | mJ | KB")
            for m in names:
                r = agg(tr, m, si, "risk"); c = agg(tr, m, si, "coverage"); e = agg(tr, m, si, "edge")
                ab = agg(tr, m, si, "abstain"); sa = agg(tr, m, si, "sys_acc"); L = agg(tr, m, si, "lat_mean")
                L95 = agg(tr, m, si, "lat_p95"); En = agg(tr, m, si, "energy_mj"); U = agg(tr, m, si, "uplink_kb")
                vp, vu = ci_viol(tr, m, si)
                OUT[tb].setdefault(group, {}).setdefault(sc, {})[m] = dict(
                    risk=r[0], risk_sd=r[1], viol=vp, viol_ub=vu, cov=c[0], cov_sd=c[1], edge=e[0], abst=ab[0],
                    sysacc=sa[0], lat=L[0], lat_sd=L[1], lat95=L95[0], mj=En[0], kb=U[0])
                lines.append(f"{m} | {100*r[0]:.2f}±{100*r[1]:.2f} | {100*vp:.1f} ({100*vu:.1f}) | {100*c[0]:.1f}±{100*c[1]:.1f} | "
                             f"{100*e[0]:.1f} | {100*ab[0]:.1f} | {100*sa[0]:.1f} | {L[0]:.1f}±{L[1]:.1f} | {L95[0]:.1f} | {En[0]:.1f} | {U[0]:.2f}")

# ---------------- extra: reliability quality ----------------
for tb in TBS:
    rel = X[tb]["rel"]; OUT[tb]["rel"] = {}
    lines.append(f"\n[REL] {TB[tb]}")
    for sc in SC:
        rows = [r for r in rel if r["scen"] == sc]
        d = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("seed", "scen")}
        d.update({k + "_sd": float(np.std([r[k] for r in rows])) for k in rows[0] if k.startswith("auroc")})
        OUT[tb]["rel"][sc] = d
        lines.append(f"{SCN[sc]}: edgeacc {d['edge_acc']:.3f} cloudacc {d['cloud_acc']:.3f} | AUROC MSP {d['auroc_MSP']:.3f} "
                     f"Re {d['auroc_Re_full']:.3f} noQ {d['auroc_Re_no_quality']:.3f} noD {d['auroc_Re_no_drift']:.3f} "
                     f"noU {d['auroc_Re_no_uncert']:.3f} | ECE MSP {d['ece_MSP']:.3f} Re {d['ece_Re_full']:.3f} | "
                     f"cloud AUROC cpmax {d['auroc_cloud_cpmax']:.3f} Rc {d['auroc_cloud_Rc']:.3f} ECE cp {d['ece_cloud_cpmax']:.3f} Rc {d['ece_cloud_Rc']:.3f}")
    # diagnostics
    dg = X[tb]["diag"]; OUT[tb]["diag"] = {}
    lines.append(f"\n[DIAG] {TB[tb]} risk in lowest-reliability stratum (accepted), max per-predicted-class risk")
    for sc in ["M0", "S_severe", "S_unseen"]:
        for meth in ["ours", "global"]:
            rows = [r for r in dg if r["scen"] == sc and r["method"] == meth]
            s0 = np.array([r["strat"][0][0] for r in rows], float); n0 = np.array([r["strat"][0][1] for r in rows])
            s1 = np.array([r["strat"][1][0] for r in rows], float)
            mc = np.array([r["max_cls_risk"] for r in rows], float); ov = np.array([r["overall"] for r in rows])
            d = dict(s0=float(np.nanmean(s0)) if np.isfinite(s0).any() else None, n0=float(n0.mean()),
                     s1=float(np.nanmean(s1)) if np.isfinite(s1).any() else None,
                     maxcls=float(np.nanmean(mc)), overall=float(ov.mean()),
                     maxcls_viol=float(np.nanmean(mc > A)))
            OUT[tb]["diag"].setdefault(sc, {})[meth] = d
            lines.append(f"{sc} {meth}: stratum0 risk {d['s0']} (n acc {d['n0']:.0f}) stratum1 {d['s1']} | maxcls {d['maxcls']:.3f} "
                         f"frac(maxcls>a) {d['maxcls_viol']:.2f} | overall {d['overall']:.3f}")

open(os.path.join(RES, "summary.txt"), "w").write("\n".join(lines))
json.dump(OUT, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
print("\n".join(lines))

# figures are drawn by scripts/figures.py from results/summary.json
OUT["rtt"] = {tb: {m: {x: float(np.mean([r["res"][m]["lat_mean"] for r in X[tb]["rtt"] if r["rtt"] == x]))
                       for x in [10, 20, 40, 80, 160]} for m in ["Cloud only", "MSP cascade (0.9)", "Global LTT 3-way (MSP)", "RG-SInfer (ours, G=3)"]}
              for tb in TBS}
OUT["rtt_cov"] = {tb: {x: float(np.mean([r["res"]["RG-SInfer (ours, G=3)"]["coverage"] for r in X[tb]["rtt"] if r["rtt"] == x]))
                       for x in [10, 20, 40, 80, 160]} for tb in TBS}
OUT["sweep"] = {tb: {m: {str(a): {k: float(np.mean([s["res"][m][si][k] for s in X[tb]["sweep"] if s["alpha"] == a]))
                                  for k in ["risk", "coverage", "violate"]} for a in [0.02, 0.05, 0.10, 0.15, 0.20]}
                     for m in ["RG-SInfer (ours, G=3)", "w/o stratification (G=1)", "Global LTT 3-way (MSP)", "SGR cloud-selective", "APS conformal cascade"]
                     for si in [0]} for tb in TBS}
OUT["sweep_sev"] = {tb: {m: {str(a): {k: float(np.mean([s["res"][m][1][k] for s in X[tb]["sweep"] if s["alpha"] == a]))
                                      for k in ["risk", "coverage", "violate"]} for a in [0.02, 0.05, 0.10, 0.15, 0.20]}
                         for m in ["RG-SInfer (ours, G=3)", "w/o stratification (G=1)", "Global LTT 3-way (MSP)", "SGR cloud-selective"]}
                    for tb in TBS}
OUT["testbeds"] = TBS; OUT["delta"] = R["delta"]; OUT["alpha"] = A
json.dump(OUT, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
print("\nRTT", json.dumps(OUT["rtt"], indent=0)); print("RTTcov", OUT["rtt_cov"])
