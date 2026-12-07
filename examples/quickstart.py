"""Quick start: RG-SInfer end to end on Digits-C in about one minute on a laptop CPU.

1. Train the edge model, the cloud model, the cue extractors and the dual-head reliability estimator.
2. Certify an edge/cloud/abstain policy per reliability stratum (Algorithm 1) at alpha = delta = 0.05.
3. Evaluate it in-distribution and under the severity shift, next to the uncertified softmax cascade.
4. Run the stratum-conditional shift monitor (Algorithm 3) on a stream that switches to unseen corruptions.
Run from the repository root:  python examples/quickstart.py
"""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")
from rgsinfer import calib as C, data as D
from rgsinfer.pipeline import Bench
from rgsinfer.monitor import NoveltyScore, MondrianMonitor

ALPHA, DELTA, RHO, G = 0.05, 0.05, 2.0, 3
rng = np.random.default_rng(0)
bench = Bench("digits", seed=0)                        # step 1
print(f"edge clean accuracy {bench.edge_clean_acc:.3f}, reliability-head parameters {bench.n_rel_params}")

tb = C.Testbed()                                       # emulated edge-cloud link (assumed constants)
cal_pool, test_pool = bench.split_pools(rng)
Scal = bench.draw(4000, "M0", rng, cal_pool)
Vcal = bench.view(Scal, "full", G)
cfgs, info = C.calibrate_stratified(Vcal, ALPHA, DELTA, tb, RHO, rng, G)      # step 2
for g in range(G):
    print(f"stratum {g}: n = {info[g]['n']}, certified configs = {info[g]['certified']}, chosen (lambda_e, lambda_c, lambda_p) = {None if cfgs[g] is None else tuple(round(float(v), 3) for v in cfgs[g])}")

for mix in ["M0", "S_severe"]:                         # step 3
    S = bench.draw(3000, mix, rng, test_pool)
    ours = C.metrics(S, C.route_stratified(bench.view(S, "full", G), cfgs), tb, rng, alpha=ALPHA)
    msp = C.metrics(S, np.where(S["epmax"] >= 0.9, 0, 1), tb, rng, alpha=ALPHA)
    print(f"{mix:9s} RG-SInfer: risk {ours['risk']:.3f} coverage {ours['coverage']:.3f} latency {ours['lat_mean']:.1f} ms | "
          f"softmax cascade: risk {msp['risk']:.3f} latency {msp['lat_mean']:.1f} ms")

# step 4: label-free monitor on 1,000 in-distribution inputs followed by 2,000 with unseen corruptions
tr = bench.base["trB"]
Xr, yr, kr, sr = D.sample_digits(bench.Xb[tr], bench.yb[tr], 6000, "TRAIN_SEEN", rng)
nov = NoveltyScore(10).fit(bench.featurize(Xr, yr, kr, sr)["cues"])
mon = MondrianMonitor(nov(Scal["cues"]), Vcal["stratum"], G, delta_m=0.01, rng=np.random.default_rng(1))
S1, S2 = bench.draw(1000, "M0", rng, test_pool), bench.draw(2000, "S_unseen", rng, test_pool)
scores = np.r_[nov(S1["cues"]), nov(S2["cues"])]
strata = np.r_[bench.view(S1, "full", G)["stratum"], bench.view(S2, "full", G)["stratum"]]
for t in range(len(scores)):
    mon.step(scores[t], strata[t])
    if mon.alarm_t is not None:
        break
print("monitor alarm at input", mon.alarm_t, "(change point at input 1000)")
