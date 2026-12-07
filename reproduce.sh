#!/usr/bin/env bash
# Reproduces every table and figure of the paper from scratch (about 70 min on 2 CPU cores).
# Pre-computed raw results are already in results/, so steps 2-6 can be skipped and
# only the analysis steps (7-10) re-run in about a minute.
set -euo pipefail
cd "$(dirname "$0")"
export FMNIST_DIR=${FMNIST_DIR:-data/fashion}
python scripts/download_fmnist.py "$FMNIST_DIR"                            # 1. data (only download)
python scripts/smoke.py                                                    # 2. sanity check (~1 min)
python scripts/run_all.py 40 0.05                                          # 3. Digits-C + SynHAR-C main trials (~11 min)
python scripts/run_extra.py                                                # 4. reliability quality, alpha sweep, RTT, diagnostics (~8 min)
python scripts/run_fmnist.py 40 .cache results                             # 5. Fashion-MNIST-C, all experiments (~25 min)
python scripts/run_monitor.py 20 .cache results                            # 6. streaming shift monitor (~13 min)
python scripts/analyze.py                                                  # 7. Tables IV-IX -> results/summary.{txt,json}
python scripts/analyze_monitor.py results/raw_monitor.pkl results          # 8. Table X -> results/summary_monitor.json, Fig. 8
cp results/fig8_monitor.png figures/
python scripts/figures.py results/summary.json figures                     # 9. Figs. 4-7
python scripts/make_diagrams.py                                            # 10. Figs. 1-3
