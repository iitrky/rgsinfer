"""RG-SInfer: stratified risk-certified edge/cloud/abstain routing with a stratum-conditional shift monitor.

Modules
-------
data      Digits-C and SynHAR-C testbeds (generators, corruptions, mixtures)
fmnist    Fashion-MNIST-C testbed (loader, corruptions, FMBench)
models    edge / cloud models, cue extractors, drift cue, dual-head reliability estimator
calib     emulated edge-cloud link, routing policy, p-values, Pareto testing, stratified calibration
pipeline  Bench (trains everything for one testbed and seed) and all baselines / ablations
monitor   support-novelty score, Simple Jumper betting martingale, Mondrian and pooled monitors
"""
__version__ = "1.0.0"
