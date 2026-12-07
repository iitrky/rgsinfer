# Implementation details

This document maps every part of the paper to the code, lists all settings, and describes the
files the experiments write. Section, equation, table and algorithm numbers refer to the manuscript
*"Stratified Risk Certified Routing for Reliable Edge Cloud Inference under Corruption Shift"*.

## 1. Paper-to-code map

| Paper | What | Code |
|---|---|---|
| Sec. IV-A, Eq. (1) | edge model f_e, cloud model f_c | `models.EdgeMLP`, `models.EdgeLinear`, `models.CloudEnsemble` |
| Sec. IV-B, Eqs. (2)-(4) | three-way policy a_θ(x), actions E / C / A0 / A1, selective risk | `calib.route`, `calib.metrics` |
| Sec. IV-C, Eqs. (5)-(7) | latency, energy, uplink, operating cost J | `calib.Testbed.cost`, `calib.Testbed.expected`, `calib.cost_J` |
| Sec. IV-D, Eqs. (8)-(9) | reliability strata s(x), stratum-proportion shift class | `pipeline.Bench.view` (cut-points `Bench.cuts`) |
| Sec. V-A | preprocessing and input representation | `data.sample_digits`, `data.random_affine`, `fmnist.shift`, `data.gen_har`, `models.har_stats`, `models.har_cloud_feats` |
| Sec. V-B, Eq. (10) | quality cue Q(x) | `models.quality_cues_img`, `fmnist.quality_cues`, `models.quality_cues_har` |
| Sec. V-B, Eq. (11) | uncertainty cue U(x) | `models.softmax_stats` |
| Sec. V-B, Eq. (12) | drift cue D(x), Mahalanobis on the edge embedding | `models.DriftCue` |
| Sec. V-C, Eqs. (13)-(14) | dual-head reliability estimator (R_e, R_c), 834 parameters | `models.DualHeadReliability`, cues assembled by `models.build_cues` |
| Sec. V-D, Eq. (15) | conditional binomial p-value | `calib.pvals` |
| Sec. V-E, Eqs. (16)-(18), Algorithm 1 | Pareto-ordered fixed-sequence testing per stratum, δ/G per stratum | `calib.grid_counts`, `calib.pareto_front`, `calib.calibrate_ltt`, `calib.calibrate_stratified` |
| Algorithm 2 | run-time routing on the device | `calib.route_stratified` |
| Sec. V-F, Theorem 1, Prop. 2, Eq. (19) | guarantees | (proof; checked empirically by `violate` in `calib.metrics`) |
| Sec. V-H, Eq. (20) | support-novelty score ν(x), k = 10 | `monitor.NoveltyScore` |
| Sec. V-H, Eq. (21) | online Mondrian p-value | `monitor.MondrianMonitor.step` |
| Sec. V-H, Eq. (22) | one-sided Simple Jumper martingale, ε ∈ {0, ½, 1}, J = 0.01 | `monitor.SimpleJumper` |
| Sec. V-H, Eq. (23), Algorithm 3 | alarm at M_t ≥ 1/δ_m, then abstain | `monitor.MondrianMonitor`, `scripts/run_monitor.py::run_stream` |
| Sec. VI, Table III | testbeds, models, emulator constants | `data.py`, `fmnist.py`, `pipeline.Bench`, `fmnist.FMBench`, `calib.Testbed` |
| Sec. VI-C | nine baselines | `pipeline.run_methods` (see Sec. 4 below) |
| Tables IV-VII, Figs. 4-7 | main results, reliability quality, α sweep, RTT sensitivity | `scripts/run_all.py`, `run_extra.py`, `run_fmnist.py` → `analyze.py`, `figures.py` |
| Tables VIII-IX | ablations, number of strata G | `pipeline.run_methods(which="ablation")` |
| Table X, Fig. 8 | online shift monitoring | `scripts/run_monitor.py` → `scripts/analyze_monitor.py` |
| Figs. 1-3 | system-model diagrams | `scripts/make_diagrams.py` |

## 2. Settings used in the paper

| Setting | Value | Where |
|---|---|---|
| risk level α, error level δ | 0.05, 0.05 | driver scripts (`ALPHA`, `DELTA`) |
| abstention price ρ | 2 | driver scripts (`RHO`) |
| number of strata G | 3 (sweep 1, 2, 3, 4, 6) | `G_list` in `Bench`, `FMBench` |
| optimisation split γ | 0.3 | `calib.calibrate_ltt(opt_frac=0.3)` |
| threshold grid Λ | 17 × 12 × 15 = 3,060 configurations | `calib.LE_GRID`, `LC_GRID`, `LP_GRID`, `calib.all_cfgs` |
| calibration / test size per trial | 4,000 / 3,000 draws | `NCAL`, `NTEST` |
| model seeds × trials | 3 × 40 per testbed (monitor: 3 × 20) | driver scripts |
| novelty reference set | N_ref = 6,000 draws from the training conditions, k = 10 | `scripts/run_monitor.py` |
| monitor | δ_m = 0.01, J = 0.01, stream = 1,000 M0 then 2,000 test-scenario inputs | `scripts/run_monitor.py` |

A grid value of 1.01 means the gate never opens (for example λ_e = 1.01: never answer on the edge).

### Models

| Testbed | Edge model | Cloud model | Reliability heads |
|---|---|---|---|
| Fashion-MNIST-C | MLP, 784-32-10 (`EdgeMLP`, early stopping) | 3 × MLP 784-512-256-10, trained on clean + seen-corrupted draws | 2 × MLP (32 hidden) on standardised cues |
| Digits-C | MLP, 64-16-10 | 3 × MLP 64-256-128-10 | same |
| SynHAR-C | logistic regression on 24 per-channel statistics | 3 × MLP on 282 features | same |

### Emulated link (`calib.Testbed`, assumptions, not measurements)

t_e = 6 ms, t_r = 0.2 ms (or the measured cue + head time if larger), payload 10 KB,
bandwidth log-normal (median 20 Mbps, σ = 0.4), round-trip time log-normal (median 40 ms, σ = 0.5),
cloud compute 15 ms, P_e = 4 W, P_tx = 1.2 W, P_w = 0.25 W.

### Mixtures (`data.mixture`, `data.har_mixture`, `fmnist.mixture`)

| Name | Meaning | Composition |
|---|---|---|
| `M0` | calibration / in-distribution | 40% clean, 60% seen families at severities 1-5 |
| `S_severe` | severity (stratum-proportion) shift | 10% clean, 90% seen families at severities 4-5 |
| `S_unseen` | new corruption families | 40% clean, 60% unseen families at severities 1-5 |
| `S_clean` | clean-only shift | 100% clean |
| `TRAIN_SEEN` | training of the cloud model and the heads | as `M0` |

Seen image families: Gaussian noise, Gaussian blur, contrast loss, pixel dropout.
Unseen image families: block occlusion, horizontal motion blur, salt-and-pepper noise, grey-level quantisation.
Seen sensor families: additive noise, missing segments, linear bias drift.
Unseen sensor families: channel dropout, saturation, time warping.

## 3. Data splits

* **Fashion-MNIST-C.** Per model seed, 70% of the 60,000 training images train f_e and f_c, 30% form the
  reliability pool D_B. The 10,000 test images are re-split in every trial into disjoint calibration
  and test halves; every draw is shifted by up to one pixel and corrupted according to its mixture.
* **Digits-C (small-pool sanity check).** The 1,797 scikit-learn digits are split per seed into
  training (35%), D_B (15%) and an evaluation pool (50%, about 900 images) that is re-split into
  calibration and test halves of about 450 base images in every trial. Draws reuse base images under
  different warps and corruptions, so the guarantees hold only approximately on this testbed.
* **SynHAR-C.** A seeded generator (`data.gen_har`) produces a fresh window for every draw.

## 4. Methods compared (`pipeline.run_methods`)

Edge only; Cloud only; MSP cascade (threshold 0.9); Learned router (R_e ≥ 0.5); SGR edge-selective;
SGR cloud-selective; LTT two-way cascade (CALM-style); APS conformal cascade; Global LTT three-way (MSP);
**RG-SInfer (ours, G = 3)**. Ablations: w/o stratification (G = 1); w/o reliability heads (MSP);
w/o quality, drift or uncertainty cue; w/o pre-uplink abstention; w/o post-uplink abstention;
w/o abstention (two-way); Bonferroni over the grid instead of Pareto testing.

## 5. Output files

| File | Written by | Content |
|---|---|---|
| `results/raw_alpha0.05.pkl` | `run_all.py` | per-trial metrics of every method, Digits-C and SynHAR-C |
| `results/extra.pkl` | `run_extra.py` | reliability AUROC / ECE, α sweep, RTT sweep, per-stratum and per-class diagnostics |
| `results/raw_fmnist.pkl` | `run_fmnist.py` | all of the above for Fashion-MNIST-C |
| `results/raw_monitor.pkl` | `run_monitor.py` | 720 monitored streams: alarm time and pre/post-change metrics per monitor |
| `results/summary.txt`, `summary.json` | `analyze.py` | Tables IV-IX |
| `results/summary_monitor.json` | `analyze_monitor.py` | Table X |

Each per-trial metric dictionary (`calib.metrics`) holds: `risk` (selective risk), `coverage`, `edge`,
`cloud`, `abstain` fractions, `sys_acc`, `lat_mean`, `lat_p95` (ms), `energy_mj` (mJ per input),
`uplink_kb`, and `violate` (1 if risk > α).

## 6. Notes and known deviations

* **Monitor timing.** In `run_monitor.py` the input on which the martingale first crosses 1/δ_m is
  still routed by the certified policy and abstention starts with the next input. Algorithm 3 in
  the paper abstains on the crossing input itself. The difference is one input per alarmed stream.
* **Randomness.** All seeds are fixed in the drivers; results are reproducible to the last digit on
  the same library versions. Other versions of scikit-learn can change the trained models slightly.
* **Run time** (2 vCPU, no GPU): `run_all.py` ≈ 11 min, `run_extra.py` ≈ 8 min, `run_fmnist.py` ≈ 25 min,
  `run_monitor.py` ≈ 13 min, analysis and figures < 1 min, `examples/quickstart.py` ≈ 1 min.
