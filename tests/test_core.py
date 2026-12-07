"""Fast unit tests (about 20 s). Run from the repository root:  python -m pytest -q tests   or   python tests/test_core.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rgsinfer import calib as C
from rgsinfer.monitor import SimpleJumper, MondrianMonitor, NoveltyScore


def test_route_actions():
    S = dict(Re=np.array([0.95, 0.4, 0.4, 0.4]), Rc=np.array([0.9, 0.9, 0.9, 0.1]),
             cpmax=np.array([0.99, 0.99, 0.5, 0.99]))
    a = C.route(S, (0.9, 0.5, 0.8))
    assert a.tolist() == [0, 1, 3, 2]          # edge, cloud, abstain after uplink, abstain before uplink


def test_pvalues_valid_under_null():
    # binomial p-value is super-uniform when the true risk equals alpha
    rng = np.random.default_rng(0); alpha = 0.05
    acc = np.full(20000, 400); err = rng.binomial(400, alpha, 20000)
    p = C.pvals(acc, err, alpha)
    assert (p <= 0.05).mean() <= 0.05 + 0.01


def test_betting_functions_integrate_to_one():
    u = np.linspace(0, 1, 100001)
    for e in (0.0, 0.5, 1.0):
        assert abs(np.trapezoid(1 + e * (0.5 - u), u) - 1) < 1e-9


def test_monitor_false_alarm_under_stratum_shift():
    # Prop. 3: exchangeable scores within strata, arbitrary stratum proportions -> few false alarms
    rng = np.random.default_rng(1); G = 3; alarms = 0; runs = 200
    for r in range(runs):
        cal_s = rng.integers(0, G, 1500); cal = rng.normal(cal_s, 1.0)
        st = np.where(np.arange(1500) < 500, rng.integers(0, G, 1500), 0)   # shift all mass to stratum 0
        sc = rng.normal(st, 1.0)
        m = MondrianMonitor(cal, cal_s, G, delta_m=0.05, rng=np.random.default_rng(r))
        for t in range(1500):
            m.step(sc[t], st[t])
        alarms += m.alarm_t is not None
    assert alarms / runs <= 0.05 + 0.04


def test_monitor_detects_novel_inputs():
    rng = np.random.default_rng(2); G = 3
    cal_s = rng.integers(0, G, 1500); cal = rng.normal(0, 1, 1500)
    m = MondrianMonitor(cal, cal_s, G, delta_m=0.01, rng=rng)
    for t in range(1500):
        m.step(rng.normal(3.0, 1.0), rng.integers(0, G))
    assert m.alarm_t is not None


def test_novelty_score_orders_distance():
    rng = np.random.default_rng(3); ns = NoveltyScore(10).fit(rng.normal(size=(2000, 4)))
    near, far = ns(np.zeros((1, 4)))[0], ns(np.full((1, 4), 6.0))[0]
    assert far > near


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
