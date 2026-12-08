#!/usr/bin/env bash
# Staged ChromHMM parameter selection. Run steps one at a time the first time.
set -euo pipefail
P="python3 chromhmm_ps.py -c config.yaml"

# --- 0. (optional) sanity-check the pipeline on synthetic data (true K = 7) -----
#   use a separate copy of config.yaml with heldout_chromosomes: [chr5, chr6]
#   python3 chromhmm_ps.py -c config_sim.yaml simulate --n-chrom 6 --bins 200000

# --- 1. data ----------------------------------------------------------------
$P download --dry-run        # review data/raw/manifest.tsv first
$P download                  # BAMs (+ input controls) + blacklist (~100+ GB)
$P binarize                  # ChromHMM BinarizeBam, 200 bp bins
$P mask                      # blacklisted bins -> missing ("2")

# --- 2. Stage 1: number of states K (3 restarts each, default -d) -------------
$P sweep --K 2 4 6 8 10 12 14 16 18 20 --seeds 1 2 3 --delta 0.001 --maxiter 200
$P evaluate && $P report     # -> results/report.html : pick K (elbow + interpretability)

# --- 3. Stage 2: number of restarts at the chosen K (edit K_SEL) ---------------
K_SEL=${K_SEL:-12}
$P sweep --K $K_SEL --seeds $(seq 1 15) --delta 0.001 --maxiter 200
$P evaluate && $P report     # restarts_K*.png : best-of-n curve -> pick n restarts

# --- 4. Stage 3: convergence threshold at the chosen K ----------------------
$P sweep --K $K_SEL --seeds 1 2 3 --delta 0.1 0.01 0.001 0.0001 --maxiter 500
$P evaluate && $P report     # convergence_K*.png : pick largest -d without accuracy loss

# --- 5. final model on all chromosomes with chosen parameters ---------------
# $P final --K $K_SEL --delta 0.001 --maxiter 200 --restarts 5
