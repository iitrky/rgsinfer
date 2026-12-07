"""Main experiment driver. Usage: python scripts/run_all.py [n_trials_per_seed] [alpha]"""
import sys, json, time, pickle, warnings
import numpy as np
sys.path.insert(0, '.')
warnings.filterwarnings("ignore")
from rgsinfer.pipeline import Bench, run_methods
from rgsinfer.calib import Testbed

T = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
DELTA, RHO, NCAL, NTEST = 0.05, 2.0, 4000, 3000
SCEN = ["M0", "S_severe", "S_unseen", "S_clean"]
results = {}
for name in ["digits", "har"]:
    res = []; meta = []
    for seed in range(3):
        b = Bench(name, seed); oh = b.time_overhead()
        tb = Testbed(rel_ms=max(0.2, oh["rel_ms"]))
        meta.append(dict(seed=seed, edge_clean_acc=b.edge_clean_acc, rel_params=b.n_rel_params, **oh))
        for t in range(T):
            rng = np.random.default_rng(seed * 10000 + t)
            pools = b.split_pools(rng)
            Scal = b.draw(NCAL, "M0", rng, pools[0] if pools else None)
            Stests = [b.draw(NTEST, m, rng, pools[1] if pools else None) for m in SCEN]
            out = run_methods(b, Scal, Stests, ALPHA, DELTA, tb, RHO, rng, which="all")
            res.append(out)
            if t % 10 == 0:
                print(name, seed, t, time.strftime("%H:%M:%S"), flush=True)
    results[name] = dict(trials=res, meta=meta)
pickle.dump(dict(results=results, T=T, alpha=ALPHA, delta=DELTA, rho=RHO, ncal=NCAL, ntest=NTEST, scen=SCEN),
            open(f"results/raw_alpha{ALPHA}.pkl", "wb"))
print("done")
