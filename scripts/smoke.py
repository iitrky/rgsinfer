import sys, time, numpy as np
sys.path.insert(0, '.')
from rgsinfer.pipeline import Bench
from sklearn.metrics import roc_auc_score
for name in ["digits", "har"]:
    t=time.time(); b = Bench(name, 0); print(name, "built in %.1fs"%(time.time()-t), "edge clean acc", b.edge_clean_acc, "rel params", b.n_rel_params)
    rng = np.random.default_rng(5); pools = b.split_pools(rng)
    for mix in ["S_clean","M0","S_severe","S_unseen"]:
        S = b.draw(3000, mix, rng, pools[1] if pools else None)
        print(f"  {mix:9s} edge acc {S['e_ok'].mean():.3f} cloud acc {S['c_ok'].mean():.3f} "
              f"AUROC(edge fail) MSP {roc_auc_score(~S['e_ok'], -S['epmax']):.3f} Re {roc_auc_score(~S['e_ok'], -S['Re_full']):.3f} "
              f"AUROC(cloud fail) Rc {roc_auc_score(~S['c_ok'], -S['Rc_full']):.3f} cpmax {roc_auc_score(~S['c_ok'], -S['cpmax']):.3f}")
    print(" overhead", b.time_overhead())
