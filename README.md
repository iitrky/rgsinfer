# RG-SInfer: Stratified Risk-Certified Routing for Edge-Cloud Inference

Official code for the manuscript

> R. Ramya Devi, A. Julian, and G. Arul Dalton, *"Stratified Risk Certified Routing for Reliable Edge Cloud
> Inference under Corruption Shift,"* submitted to IEEE Transactions on Neural Networks and Learning Systems, 2026.

RG-SInfer decides, for every input on an edge device, whether to **answer with the small edge model**,
**send the input to a large cloud model**, or **abstain** (before or after the uplink). It comes with two
guarantees:

1. **Stratified risk certificate.** A dual-head reliability estimator (834 parameters) predicts, before any
   transmission, whether the edge and the cloud model will be right. Its edge score defines reliability strata,
   and Pareto-ordered fixed-sequence testing (Learn-then-Test) certifies one routing configuration per stratum.
   With probability at least 1 − δ, the error rate of the answered inputs stays below α for **every
   re-weighting of the strata** (paper, Proposition 2), for example when fog or dirt raise the share of
   degraded inputs.
2. **Stratum-conditional shift monitor.** A label-free Mondrian conformal test martingale watches each stratum.
   It provably stays silent under any change in stratum proportions (Proposition 3) and raises an alarm when
   the inputs inside a stratum become novel, for example unseen corruption families; the router then abstains.

![System overview](figures/fig1_architecture.png)

## Headline results (from the paper)

| | Fashion-MNIST-C | Digits-C (sanity check) | SynHAR-C |
|---|---|---|---|
| Violations of the 5% risk target, in-distribution (120 trials) | 0% | 0% | 0% |
| Violations under a severity shift (marginally certified routers: 31.7%-100%) | 0.8% | 3.3% | 0.8% |
| Mean latency reduction vs. cloud-only | 79% | 66% | 32% |
| Unseen corruptions: streams with a monitor alarm (median delay) | 100% (263 inputs) | 100% (130) | 100% (97) |
| Wrong automatic answers per 1,000 inputs after an unseen shift: none → monitor | 26.8 → 3.7 | 24.5 → 1.6 | 113.6 → 5.9 |

Limitations reported in the paper: the certificate does not cover unseen corruption families (the monitor
detects them, but only after a delay), the guarantee is per stratum and not per class, latency and energy come
from an emulated link with assumed constants, and the models are small CPU-trained networks.

## Repository layout

```
rgsinfer/                 the library
  data.py                 Digits-C and SynHAR-C testbeds: generators, corruption families, mixtures
  fmnist.py               Fashion-MNIST-C testbed: loader, corruptions, FMBench
  models.py               edge / cloud models, quality / uncertainty / drift cues, dual-head reliability estimator
  calib.py                emulated edge-cloud link, routing policy, p-values, Pareto testing, stratified calibration
  pipeline.py             Bench (trains everything for one testbed and seed), all baselines and ablations
  monitor.py              support-novelty score, Simple Jumper martingale, Mondrian (per-stratum) and pooled monitors
scripts/
  download_fmnist.py      fetches the four official Fashion-MNIST files
  smoke.py                one-minute sanity check
  run_all.py              main experiment on Digits-C and SynHAR-C (Tables IV, V, VIII, IX)
  run_extra.py            reliability quality, α sweep, RTT sensitivity, per-stratum / per-class diagnostics
  run_fmnist.py           all of the above on Fashion-MNIST-C
  run_monitor.py          streaming shift-monitor experiment (Table X)
  analyze.py              raw results → results/summary.txt, summary.json
  analyze_monitor.py      raw monitor results → results/summary_monitor.json, Fig. 8
  figures.py              Figs. 4-7
  make_diagrams.py        Figs. 1-3
examples/quickstart.py    the whole method on Digits-C in about one minute
tests/test_core.py        unit tests (routing, p-value validity, monitor false-alarm control, detection)
docs/IMPLEMENTATION.md    paper-to-code map, every setting, data splits, output formats, known deviations
results/                  raw per-trial results and summaries used in the paper
figures/                  all figures of the paper
reproduce.sh              runs everything end to end
```

## Installation

Python 3.10 or later, CPU only.

```bash
git clone https://github.com/<your-account>/rgsinfer.git
cd rgsinfer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

```bash
python tests/test_core.py          # about 2 s
python examples/quickstart.py      # about 1 min
```

The quick start trains the models on Digits-C, certifies a policy per stratum, compares it with the
uncertified softmax cascade in-distribution and under the severity shift, and runs the monitor on a stream
that switches to unseen corruptions. Output on our machine:

```
edge clean accuracy 0.971, reliability-head parameters 834
stratum 0: n = 1347, certified configs = 0, chosen (lambda_e, lambda_c, lambda_p) = None
stratum 1: n = 1424, certified configs = 1, chosen (lambda_e, lambda_c, lambda_p) = (0.95, 0.9, 0.97)
stratum 2: n = 1229, certified configs = 6, chosen (lambda_e, lambda_c, lambda_p) = (0.5, 0.0, 0.0)
M0        RG-SInfer: risk 0.023 coverage 0.451 latency 16.4 ms | softmax cascade: risk 0.234 latency 29.3 ms
S_severe  RG-SInfer: risk 0.019 coverage 0.087 latency 8.2 ms | softmax cascade: risk 0.478 latency 37.1 ms
monitor alarm at input 1108 (change point at input 1000)
```

The lowest-reliability stratum gets no certified configuration and abstains on all its inputs, as the
method intends when no threshold meets the risk target.

### Using the library

```python
from rgsinfer import calib as C
from rgsinfer.pipeline import Bench
import numpy as np

rng = np.random.default_rng(0)
bench = Bench("digits", seed=0)                                    # or "har"; Fashion-MNIST-C: fmnist.get_bench
cal_pool, test_pool = bench.split_pools(rng)
Scal = bench.draw(4000, "M0", rng, cal_pool)                       # labelled calibration draws
cfgs, info = C.calibrate_stratified(bench.view(Scal, "full", 3), alpha=0.05, delta=0.05,
                                    tb=C.Testbed(), rho=2.0, rng=rng, G=3)    # Algorithm 1
S = bench.draw(3000, "S_severe", rng, test_pool)
actions = C.route_stratified(bench.view(S, "full", 3), cfgs)       # Algorithm 2: 0 edge, 1 cloud, 2/3 abstain
print(C.metrics(S, actions, C.Testbed(), rng, alpha=0.05))
```

## Reproducing the paper

All randomness is seeded. The raw results used in the paper are already in `results/`, so the tables and
figures can be regenerated in about a minute without re-running the experiments:

```bash
python scripts/analyze.py                                       # Tables IV-IX
python scripts/analyze_monitor.py results/raw_monitor.pkl results  # Table X, Fig. 8
python scripts/figures.py results/summary.json figures          # Figs. 4-7
python scripts/make_diagrams.py                                 # Figs. 1-3
```

To re-run every experiment from scratch (about 70 minutes on 2 CPU cores):

```bash
bash reproduce.sh
```

| Paper item | Script | Time (2 vCPU) |
|---|---|---|
| Tables IV, V, VIII, IX (Digits-C, SynHAR-C) | `scripts/run_all.py 40 0.05` | 11 min |
| Table VI, Fig. 5-7 inputs (Digits-C, SynHAR-C) | `scripts/run_extra.py` | 8 min |
| All Fashion-MNIST-C results | `scripts/run_fmnist.py 40 .cache results` | 25 min |
| Table X, Fig. 8 | `scripts/run_monitor.py 20 .cache results` | 13 min |

Data: Digits-C uses `sklearn.datasets.load_digits`, SynHAR-C a seeded generator, and Fashion-MNIST
(Xiao et al., 2017) is downloaded by `scripts/download_fmnist.py` into `data/fashion/`
(or set `FMNIST_DIR` to a folder that holds the four `.gz` files).

Environment used for the paper: Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1,
matplotlib 3.11.2, 2 vCPU Linux, no GPU. Other library versions may change trained models slightly.

See [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) for the mapping from every equation, algorithm and
table of the paper to the code, all hyperparameters, the data splits and the output file formats.

## Citation

If you use this code, please cite the paper (see also `CITATION.cff`):

```bibtex
@article{ramyadevi2026rgsinfer,
  author  = {Ramya Devi, R. and Julian, Anitha and Arul Dalton, G.},
  title   = {Stratified Risk Certified Routing for Reliable Edge Cloud Inference under Corruption Shift},
  journal = {Submitted to IEEE Transactions on Neural Networks and Learning Systems},
  year    = {2026}
}
```

## License

MIT, see [`LICENSE`](LICENSE).

## Acknowledgment

The generative AI assistant Claude (Anthropic) helped develop this code and run the experiments; the authors
verified the code and results and take full responsibility for them.

## Contact

G. Arul Dalton, Department of Computer Science and Engineering, Saveetha Engineering College, Chennai, India
(aruldalton@saveetha.ac.in).
