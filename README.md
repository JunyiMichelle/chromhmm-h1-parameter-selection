# ChromHMM chromatin-state learning with parameter selection

This pipeline learns chromatin states for one ENCODE cell type (H1-hESC by default) from 11 histone marks. It chooses **K (number of states)**, **number of random restarts**, and the **convergence threshold (`-d`)**, using held-out log-likelihood as the main metric and biological interpretability as a second check.

## Setup
```bash
# ChromHMM (Java): https://ernstlab.github.io/ChromHMM/  -> unzip so that ChromHMM/ChromHMM.jar exists
pip install numpy pandas scipy matplotlib pyyaml numba
```
Edit `config.yaml` to set the cell type, marks, held-out chromosomes, memory and threads.

## Steps (see `run_workflow.sh`)
| step | what it does |
|---|---|
| `download` | Queries the ENCODE API for released GRCh38 histone ChIP-seq of the cell type. For each mark it picks the experiment with the fewest audit flags (you can override this in `experiment_override`). It writes `data/raw/manifest.tsv` and downloads the filtered BAMs, the matched input controls and the hg38 blacklist. Run `--dry-run` first. |
| `binarize` | Writes the `cellmarkfiletable` (replicates pooled, with controls) and runs `BinarizeBam -b 200`. |
| `mask` | Sets bins that overlap the blacklist to `2`, which ChromHMM reads as missing data. They are skipped in training, and the held-out likelihood marginalises over them. |
| `sweep` | Runs `LearnModel` over K × seeds × `-d`. It trains on every chromosome **except** `heldout_chromosomes` (via `-f`). Each seed with `-init random` counts as one restart. Runs are resumable and can run in parallel. |
| `evaluate` | Computes, for each run: training LL and iterations (from ChromHMM), **held-out LL per bin** (our own forward algorithm, checked against brute force), BIC, state redundancy, restart stability (Hungarian-matched emissions against the best restart) and rule-based state labels. |
| `report` | Writes `results/report.html` and `results/summary_by_setting.csv`. |
| `final` | Retrains the chosen setting on all chromosomes with N restarts and keeps the best by training LL. Then it runs `OverlapEnrichment` (TSS, CpG islands, exons…), `NeighborhoodEnrichment` and `MakeBrowserFiles`. |

## How each parameter is selected
* **K**: plot held-out LL/bin against K and find the elbow where the marginal gain gets small. Then pick the smallest K that (a) has no near-duplicate states (`min_state_dist`), (b) has few states sharing a label, (c) gives stable restarts, and (d) recovers every state of the largest model (`K_state_recovery.png`, the same idea as ChromHMM `CompareModels`). With ~14 M bins, BIC barely penalises extra states, so treat it only as a reference.
* **Restarts**: run many seeds at the chosen K once. `restarts_K*.png` bootstraps the expected best-of-*n* training LL and the held-out LL of the selected model. Choose *n* where the curve levels off. There's no need to rerun for each *n*.
* **Convergence threshold**: at the chosen K, compare held-out LL, iterations and run time across `-d`. Pick the largest `-d` whose accuracy matches the smallest one. Note that ChromHMM's `-d` is an *absolute* change in log-likelihood, and genome-wide LL is about −10⁸. So small thresholds often run all the way to `-r`. The `hit_maxiter` column flags runs that did this; raise `--maxiter` for this stage.
* **Biological check**: the `emissions_K*.png` heatmaps are labelled with canonical states. Examples: H3K4me3 + H3K27me3 = bivalent TSS, which should be prominent in hESC. H3K4me1 + H3K27ac = active enhancer. H3K36me3 = transcribed. H3K9me3 = heterochromatin. Confirm the labels with the `final` enrichment plots and the literature (Ernst & Kellis 2010, 2012; Roadmap 2015). The labels are heuristics; `emission_high` sets the threshold.

## Test without real data
`bash tests/run_tests.sh` runs the whole pipeline on simulated data with a 7-state ground truth. It uses a *mock* ChromHMM, so it tests this code but not ChromHMM itself. To test real ChromHMM on the simulated data, use `simulate` with a copy of the config where `heldout_chromosomes` lists simulated chromosomes, then run `sweep`.

## Compute notes
* Genome-wide `LearnModel` at K=10–20 takes about 1–4 h per run with 4 threads and needs about 8–16 GB RAM. Stage 1 above is 30 runs, so trim the K grid or seeds to fit your time.
* For faster exploration, put some chromosomes in neither the training set nor `heldout_chromosomes` (drop them from `chromosomes`), then retrain on everything in `final`.
* Held-out evaluation with numba takes seconds per model.
