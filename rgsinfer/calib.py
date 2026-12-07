"""Risk-controlled calibration of three-way (edge / cloud / abstain) routing.

Implements
  * conditional binomial p-values for selective risk (valid given the accepted count),
  * Pareto-ordered fixed-sequence testing (Laufer-Goldshtein et al., ICLR 2023) on top of
    Learn-then-Test (Angelopoulos et al.),
  * stratum-conditional calibration with a Bonferroni split of delta over strata,
  * the emulated edge-cloud testbed used to measure latency, energy and uplink load.
"""
import numpy as np
from scipy.stats import binom

LE_GRID = np.r_[np.round(np.arange(0.50, 0.9001, 0.05), 3), 0.925, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 1.01]   # edge acceptance on R_e
LC_GRID = np.r_[np.round(np.arange(0.0, 1.0001, 0.1), 2), 1.01]       # pre-cloud gate on R_c
LP_GRID = np.array([0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01])  # post-cloud gate


# ----------------------------------------------------------------------------
# Emulated testbed (all constants are stated assumptions, see paper Table 4)
# ----------------------------------------------------------------------------
class Testbed:
    def __init__(self, edge_ms=6.0, rel_ms=0.2, cloud_ms=15.0, payload_kb=10.0,
                 bw_med_mbps=20.0, bw_sigma=0.4, rtt_med_ms=40.0, rtt_sigma=0.5,
                 p_edge_w=4.0, p_tx_w=1.2, p_wait_w=0.25):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def net(self, n, rng):
        bw = self.bw_med_mbps * np.exp(rng.normal(0, self.bw_sigma, n))
        tx = self.payload_kb * 8.0 / bw  # ms (kbit / Mbps = ms)
        rtt = self.rtt_med_ms * np.exp(rng.normal(0, self.rtt_sigma, n))
        return tx, rtt

    def expected(self):
        """Mean per-action latency (ms) under the network model, used only inside the cost J."""
        tx = self.payload_kb * 8.0 / self.bw_med_mbps * np.exp(self.bw_sigma ** 2 / 2)
        rtt = self.rtt_med_ms * np.exp(self.rtt_sigma ** 2 / 2)
        local = self.edge_ms + self.rel_ms
        return dict(edge=local, abstain_pre=local, cloud=local + tx + rtt + self.cloud_ms,
                    cloud_only=tx + rtt + self.cloud_ms)

    def cost(self, actions, rng, cloud_only=False):
        """actions: array of {0: edge, 1: cloud-accepted, 2: abstain-pre, 3: abstain-post}."""
        n = len(actions); tx, rtt = self.net(n, rng)
        local_ms = 0.0 if cloud_only else self.edge_ms + self.rel_ms
        local_j = 0.0 if cloud_only else self.p_edge_w * self.edge_ms / 1e3
        remote = (actions == 1) | (actions == 3)
        lat = local_ms + remote * (tx + rtt + self.cloud_ms)
        en = local_j + remote * (self.p_tx_w * tx + self.p_wait_w * (rtt + self.cloud_ms)) / 1e3
        upl = remote * self.payload_kb
        return lat, en, upl


# ----------------------------------------------------------------------------
# Policy evaluation on a labelled set
# ----------------------------------------------------------------------------
def route(S, cfg):
    """Return action codes for a single configuration cfg=(le, lc, lp)."""
    le, lc, lp = cfg
    a = np.full(len(S["Re"]), 2)
    edge = S["Re"] >= le
    send = (~edge) & (S["Rc"] >= lc)
    a[edge] = 0
    a[send & (S["cpmax"] >= lp)] = 1
    a[send & (S["cpmax"] < lp)] = 3
    return a


def grid_counts(S, idx=None):
    """Vectorised counts over the full (le, lc, lp) grid. Returns dict of arrays [nE, nC, nP]."""
    Re, Rc, cp, eok, cok = (S[k] if idx is None else S[k][idx] for k in ("Re", "Rc", "cpmax", "e_ok", "c_ok"))
    nE, nC, nP = len(LE_GRID), len(LC_GRID), len(LP_GRID)
    acc = np.zeros((nE, nC, nP)); err = np.zeros_like(acc); ab = np.zeros_like(acc); cl = np.zeros_like(acc)
    for i, le in enumerate(LE_GRID):
        edge = Re >= le
        ne, ee = edge.sum(), (edge & ~eok).sum()
        rest = ~edge
        for j, lc in enumerate(LC_GRID):
            send = rest & (Rc >= lc)
            cps, oks = cp[send], cok[send]
            accp = cps[:, None] >= LP_GRID[None, :]
            nacc_c = accp.sum(0); nerr_c = (accp & ~oks[:, None]).sum(0)
            acc[i, j] = ne + nacc_c; err[i, j] = ee + nerr_c
            cl[i, j] = send.sum()  # uplinked (accepted or post-abstained)
            ab[i, j] = len(Re) - ne - nacc_c
    return dict(acc=acc, err=err, abst=ab, sent=cl, n=len(Re))


def pvals(acc, err, alpha):
    p = np.ones(np.shape(acc), dtype=float)  # float even for integer counts
    m = acc > 0
    p[m] = binom.cdf(err[m], acc[m], alpha)
    return p


def cost_J(c, tb, rho):
    e = tb.expected(); n = c["n"]
    lat = (e["edge"] * n + (e["cloud"] - e["edge"]) * c["sent"]) / n
    return lat / e["cloud_only"] + rho * c["abst"] / n


def all_cfgs():
    return np.array(np.meshgrid(LE_GRID, LC_GRID, LP_GRID, indexing="ij")).reshape(3, -1).T


def pareto_front(a, b):
    """indices of points not dominated when minimising both a and b."""
    order = np.lexsort((b, a)); best = np.inf; keep = []
    for k in order:
        if b[k] < best:
            keep.append(k); best = b[k]
    return np.array(keep, int)


def calibrate_ltt(S, idx, alpha, delta, tb, rho, rng, mode="pareto", opt_frac=0.3,
                  restrict=None):
    """Return (cfg or None, info). cfg None -> abstain on every input of this stratum.
    restrict: optional boolean mask over the flattened grid (e.g. 2-way only)."""
    cfgs = all_cfgs()
    valid = np.ones(len(cfgs), bool) if restrict is None else restrict
    if len(idx) == 0:
        return None, dict(n=0, certified=0)
    if mode == "bonferroni":
        c = grid_counts(S, idx)
        p = pvals(c["acc"], c["err"], alpha).ravel(); J = cost_J(c, tb, rho).ravel()
        ok = valid & (p <= delta / valid.sum())
        if not ok.any():
            return None, dict(n=len(idx), certified=0)
        k = np.where(ok)[0][np.argmin(J[ok])]
        return tuple(cfgs[k]), dict(n=len(idx), certified=int(ok.sum()))
    perm = rng.permutation(idx); n_opt = int(opt_frac * len(perm))
    io, it = perm[:n_opt], perm[n_opt:]
    co, ct = grid_counts(S, io), grid_counts(S, it)
    po = pvals(co["acc"], co["err"], alpha).ravel(); Jo = cost_J(co, tb, rho).ravel()
    cand = np.where(valid & (co["acc"].ravel() > 0))[0]
    if len(cand) == 0:
        return None, dict(n=len(idx), certified=0)
    front = cand[pareto_front(po[cand], Jo[cand])]
    front = front[np.argsort(po[front], kind="stable")]
    pt = pvals(ct["acc"], ct["err"], alpha).ravel(); Jt = cost_J(ct, tb, rho).ravel()
    cert = []
    for k in front:  # fixed-sequence testing
        if pt[k] <= delta:
            cert.append(k)
        else:
            break
    if not cert:
        return None, dict(n=len(idx), certified=0, front=len(front))
    cert = np.array(cert); k = cert[np.argmin(Jt[cert])]
    return tuple(cfgs[k]), dict(n=len(idx), certified=len(cert), front=len(front))


def calibrate_stratified(S, alpha, delta, tb, rho, rng, G, mode="pareto", restrict=None):
    cfgs = {}; info = {}
    for g in range(G):
        idx = np.where(S["stratum"] == g)[0]
        cfgs[g], info[g] = calibrate_ltt(S, idx, alpha, delta / G, tb, rho, rng, mode, restrict=restrict)
    return cfgs, info


def route_stratified(S, cfgs):
    a = np.full(len(S["Re"]), 2)
    for g, cfg in cfgs.items():
        m = S["stratum"] == g
        if cfg is not None and m.any():
            sub = {k: v[m] for k, v in S.items() if isinstance(v, np.ndarray) and len(v) == len(m)}
            a[m] = route(sub, cfg)
    return a


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def metrics(S, a, tb, rng, cloud_only=False, alpha=None):
    n = len(a)
    ok = np.where(a == 0, S["e_ok"], np.where(a == 1, S["c_ok"], False))
    acc_mask = (a == 0) | (a == 1)
    nacc = acc_mask.sum()
    risk = 1 - ok[acc_mask].mean() if nacc else 0.0
    lat, en, upl = tb.cost(a, rng, cloud_only=cloud_only)
    out = dict(risk=risk, coverage=nacc / n, edge=(a == 0).mean(), cloud=(a == 1).mean(),
               abstain=((a == 2) | (a == 3)).mean(), sys_acc=ok.sum() / n,
               lat_mean=lat.mean(), lat_p95=np.percentile(lat, 95), energy_mj=1e3 * en.mean(),
               uplink_kb=upl.mean())
    if alpha is not None:
        out["violate"] = float(risk > alpha)
    return out
