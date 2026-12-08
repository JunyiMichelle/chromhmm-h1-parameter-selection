#!/usr/bin/env python3
"""
chromhmm_ps.py -- ChromHMM chromatin-state learning with systematic parameter selection.

Pipeline (each step is a subcommand):

  download   Query the ENCODE portal for histone ChIP-seq of one cell type, write a
             manifest, download filtered GRCh38 BAMs (+ input controls) and the blacklist.
  binarize   Build the cellmarkfiletable and run ChromHMM BinarizeBam (200 bp bins).
  mask       Set every bin overlapping the ENCODE blacklist to "2" (= missing data in
             ChromHMM), so blacklisted bins are ignored in training and evaluation.
  sweep      Run ChromHMM LearnModel over a grid of
               K (number of states) x random-restart seeds x convergence threshold (-d)
             training on all chromosomes except the held-out ones. Resumable.
  evaluate   For every finished run: training log-likelihood, iterations, run time,
             held-out log-likelihood (forward algorithm on held-out chromosomes),
             BIC, emission-based state redundancy, restart stability, and
             rule-based biological labels for every state.
  report     Figures + results/report.html to guide the choice of K, restarts and -d.
  final      Retrain the chosen (K, -d) on ALL chromosomes with N restarts, keep the
             best, and run OverlapEnrichment / NeighborhoodEnrichment / browser files.

Typical use:  see run_workflow.sh

Requirements: Java (for ChromHMM), Python >= 3.9 with numpy, pandas, scipy,
matplotlib, pyyaml; numba strongly recommended (100x faster held-out likelihood).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco(a[0]) if a and callable(a[0]) else deco

ENCODE = "https://www.encodeproject.org"
EPS = 1e-10


# =============================================================================
# Utilities
# =============================================================================
def load_config(path: str) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    for d in cfg["dirs"].values():
        Path(d).mkdir(parents=True, exist_ok=True)
    return cfg


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def open_any(path, mode="rt"):
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)


def fmt_delta(d: float) -> str:
    return f"{d:g}"


def run_name(K: int, delta: float, maxiter: int, init: str, seed: int) -> str:
    s = "info" if init == "information" else f"s{seed}"
    return f"K{K}_d{fmt_delta(delta)}_r{maxiter}_{s}"


def parse_run_name(name: str) -> dict | None:
    m = re.match(r"K(\d+)_d([^_]+)_r(\d+)_(info|s\d+)$", name)
    if not m:
        return None
    tag = m.group(4)
    return dict(K=int(m.group(1)), delta=float(m.group(2)), maxiter=int(m.group(3)),
                init="information" if tag == "info" else "random",
                seed=-1 if tag == "info" else int(tag[1:]))


def java_cmd(cfg) -> list[str]:
    return ["java", f"-mx{cfg['java_mem']}", "-jar", cfg["chromhmm_jar"]]


# =============================================================================
# Binarized-file I/O (ChromHMM format)
#   line 1: <cell>\t<chrom>
#   line 2: mark names
#   then one row per 200 bp bin, values 0/1 (2 = missing)
# =============================================================================
def binarized_files(directory: str) -> dict[str, str]:
    """Map chromosome -> binarized file path."""
    out = {}
    for f in sorted(glob.glob(os.path.join(directory, "*_binary.txt*"))):
        with open_any(f) as fh:
            chrom = fh.readline().rstrip("\n").split("\t")[1]
        out[chrom] = f
    return out


def read_binarized(path: str) -> tuple[list[str], str, np.ndarray]:
    with open_any(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        marks = fh.readline().rstrip("\n").split("\t")
    X = pd.read_csv(path, sep="\t", skiprows=2, header=None, dtype=np.int8).to_numpy()
    return marks, header[1], X


def write_binarized(path: str, cell: str, chrom: str, marks: list[str], X: np.ndarray):
    with open_any(path, "wt") as fh:
        fh.write(f"{cell}\t{chrom}\n")
        fh.write("\t".join(marks) + "\n")
        np.savetxt(fh, X, fmt="%d", delimiter="\t")


# =============================================================================
# ChromHMM model file parsing
#   header: K  M  E  loglik  iterations
#   probinit        state  prob
#   transitionprobs from   to    prob
#   emissionprobs   state  markidx markname value prob
# =============================================================================
def read_model(path: str) -> dict:
    with open(path) as fh:
        header = fh.readline().split()
        K, M = int(header[0]), int(header[1])
        pi = np.zeros(K)
        A = np.zeros((K, K))
        E = np.zeros((K, M))
        marks = [None] * M
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if p[0] == "probinit":
                pi[int(p[1]) - 1] = float(p[2])
            elif p[0] == "transitionprobs":
                A[int(p[1]) - 1, int(p[2]) - 1] = float(p[3])
            elif p[0] == "emissionprobs":
                s, mi, mname, val, prob = p[-5:]
                marks[int(mi)] = mname
                if val == "1":
                    E[int(s) - 1, int(mi)] = float(prob)
    train_ll = float(header[3]) if len(header) > 3 else np.nan
    iters = int(float(header[4])) if len(header) > 4 else -1
    return dict(K=K, M=M, pi=pi, A=A, E=E, marks=marks, train_ll=train_ll, iterations=iters)


def parse_chromhmm_log(path: str) -> pd.DataFrame:
    """Per-iteration estimated log-likelihood from LearnModel stdout."""
    rows = []
    pat = re.compile(r"^\s*(\d+)\s+(-?\d[\d.]*(?:[Ee][-+]?\d+)?)\s+")
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                m = pat.match(line)
                if m:
                    rows.append((int(m.group(1)), float(m.group(2))))
    return pd.DataFrame(rows, columns=["iteration", "loglik"]).drop_duplicates("iteration", keep="last")


# =============================================================================
# Held-out log-likelihood: scaled forward algorithm, missing data marginalised
# =============================================================================
def emission_loglik(X: np.ndarray, E: np.ndarray) -> np.ndarray:
    """log P(x_t | state k) for every bin (N x K). Marks with value 2 are skipped."""
    P = np.clip(E, EPS, 1 - EPS)
    X1 = (X == 1).astype(np.float32)
    X0 = (X == 0).astype(np.float32)
    return (X1 @ np.log(P).T.astype(np.float32) + X0 @ np.log(1 - P).T.astype(np.float32)).astype(np.float64)


@njit(cache=True)
def _forward_ll(logB, pi, A):
    N, K = logB.shape
    ll = 0.0
    alpha = np.empty(K)
    m = logB[0].max()
    s = 0.0
    for k in range(K):
        alpha[k] = pi[k] * math.exp(logB[0, k] - m)
        s += alpha[k]
    ll += math.log(s) + m
    for k in range(K):
        alpha[k] /= s
    new = np.empty(K)
    for t in range(1, N):
        m = logB[t].max()
        s = 0.0
        for j in range(K):
            acc = 0.0
            for i in range(K):
                acc += alpha[i] * A[i, j]
            new[j] = acc * math.exp(logB[t, j] - m)
            s += new[j]
        ll += math.log(s) + m
        for j in range(K):
            alpha[j] = new[j] / s
    return ll


def forward_loglik(X: np.ndarray, model: dict) -> float:
    pi = np.clip(model["pi"], EPS, None)
    pi = pi / pi.sum()
    A = np.clip(model["A"], EPS, None)
    A = A / A.sum(1, keepdims=True)
    return float(_forward_ll(emission_loglik(X, model["E"]), pi, A))


def count_params(K: int, M: int) -> int:
    return (K - 1) + K * (K - 1) + K * M


# =============================================================================
# Biological interpretation of states from emission probabilities
# =============================================================================
LABEL_ORDER = ["Active TSS", "Flanking TSS", "Bivalent TSS", "Active enhancer",
               "Poised enhancer", "Weak/primed enhancer", "Transcription 5'",
               "Strong transcription", "ZNF genes & repeats", "Heterochromatin",
               "Polycomb repressed", "Weak/other", "Quiescent"]


def label_state(e: dict, hi: float) -> str:
    g = lambda m: e.get(m, 0.0)  # noqa: E731
    H = lambda *ms: all(g(m) >= hi for m in ms)  # noqa: E731
    acet = max(g("H3K27ac"), g("H3K9ac"))
    k4me1_2 = max(g("H3K4me1"), g("H3K4me2"))
    if H("H3K4me3") and H("H3K27me3"):
        return "Bivalent TSS"
    if H("H3K4me3"):
        return "Active TSS" if acet >= hi else "Flanking TSS"
    if H("H3K9me3") and H("H3K36me3"):
        return "ZNF genes & repeats"
    if k4me1_2 >= hi and acet >= hi:
        return "Active enhancer"
    if k4me1_2 >= hi and H("H3K27me3"):
        return "Poised enhancer"
    if H("H3K36me3"):
        return "Strong transcription"
    if H("H3K79me2") or H("H4K20me1"):
        return "Transcription 5'"
    if k4me1_2 >= hi or g("H2AFZ") >= hi:
        return "Weak/primed enhancer"
    if H("H3K27me3"):
        return "Polycomb repressed"
    if H("H3K9me3"):
        return "Heterochromatin"
    if max(e.values()) < hi / 3:
        return "Quiescent"
    return "Weak/other"


def label_model(model: dict, hi: float) -> list[str]:
    return [label_state(dict(zip(model["marks"], model["E"][k])), hi) for k in range(model["K"])]


def emission_redundancy(E: np.ndarray) -> float:
    """Smallest L1/M distance between any two states' emission vectors (0 = duplicate states)."""
    K = E.shape[0]
    if K < 2:
        return np.nan
    d = np.abs(E[:, None, :] - E[None, :, :]).mean(-1)
    d[np.diag_indices(K)] = np.inf
    return float(d.min())


def match_states(E_ref: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, float]:
    """Hungarian matching of states (same K); returns perm and mean |emission diff|."""
    from scipy.optimize import linear_sum_assignment
    cost = np.abs(E_ref[:, None, :] - E[None, :, :]).mean(-1)
    r, c = linear_sum_assignment(cost)
    return c, float(cost[r, c].mean())


# =============================================================================
# 1) DOWNLOAD
# =============================================================================
def encode_get(path: str, params: dict | None = None) -> dict:
    url = ENCODE + path
    if params:
        url += "?" + urllib.parse.urlencode(params, doseq=True)
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _alignment_files(exp_acc: str, assembly: str) -> list[dict]:
    res = encode_get("/search/", {
        "type": "File", "dataset": f"/experiments/{exp_acc}/", "file_format": "bam",
        "output_type": "alignments", "assembly": assembly, "status": "released",
        "format": "json", "limit": "all",
        "field": ["accession", "href", "biological_replicates", "file_size", "date_created", "md5sum"],
    })
    files = res.get("@graph", [])
    # keep the most recent file per biological replicate (re-processed pipeline runs)
    best = {}
    for f in files:
        key = tuple(f.get("biological_replicates", []))
        if key not in best or f["date_created"] > best[key]["date_created"]:
            best[key] = f
    return list(best.values())


def cmd_download(cfg, args):
    log(f"Querying ENCODE for {cfg['cell_type']} histone ChIP-seq ...")
    res = encode_get("/search/", {
        "type": "Experiment", "assay_title": "Histone ChIP-seq",
        "biosample_ontology.term_name": cfg["cell_type"], "status": "released",
        "format": "json", "limit": "all",
        "field": ["accession", "target.label", "possible_controls", "audit", "date_released"],
    })
    exps = res["@graph"]
    severity = lambda e: (len(e.get("audit", {}).get("ERROR", [])) * 100  # noqa: E731
                          + len(e.get("audit", {}).get("NOT_COMPLIANT", [])) * 10
                          + len(e.get("audit", {}).get("WARNING", [])))
    rows = []
    for mark in cfg["marks"]:
        cands = [e for e in exps if e.get("target", {}).get("label") == mark]
        if mark in cfg.get("experiment_override", {}):
            cands = [e for e in cands if e["accession"] == cfg["experiment_override"][mark]]
        if not cands:
            log(f"  WARNING: no released {cfg['cell_type']} experiment for {mark}; skipping")
            continue
        exp = sorted(cands, key=lambda e: (severity(e), e.get("date_released", "")))[0]
        ctrl_accs = [c["accession"] if isinstance(c, dict) else c.strip("/").split("/")[-1]
                     for c in exp.get("possible_controls", [])]
        sig = _alignment_files(exp["accession"], cfg["encode_assembly"])
        ctrl = [f for ca in ctrl_accs for f in _alignment_files(ca, cfg["encode_assembly"])]
        if not sig:
            log(f"  WARNING: {mark} {exp['accession']} has no GRCh38 alignments; skipping")
            continue
        for f in sig:
            rows.append(dict(mark=mark, experiment=exp["accession"], role="signal", **_frow(f)))
        for f in ctrl:
            rows.append(dict(mark=mark, experiment=exp["accession"], role="control", **_frow(f)))
        log(f"  {mark:9s} {exp['accession']}  {len(sig)} signal BAM(s), {len(ctrl)} control BAM(s)")

    man = pd.DataFrame(rows)
    man_path = os.path.join(cfg["dirs"]["raw"], "manifest.tsv")
    man.to_csv(man_path, sep="\t", index=False)
    uniq = man.drop_duplicates("accession")
    log(f"Manifest -> {man_path}  ({len(uniq)} unique BAMs, "
        f"{uniq.file_size.sum() / 1e9:.1f} GB)")
    if args.dry_run:
        log("Dry run: review the manifest, then rerun without --dry-run.")
        return
    for _, r in uniq.iterrows():
        dest = os.path.join(cfg["dirs"]["raw"], f"{r.accession}.bam")
        if os.path.exists(dest) and os.path.getsize(dest) == r.file_size:
            continue
        log(f"  downloading {r.accession} ({r.file_size / 1e9:.2f} GB)")
        _download(ENCODE + r.href, dest, size=r.file_size, md5=r.get("md5sum"))
    bl = os.path.join(cfg["dirs"]["raw"], "blacklist.bed.gz")
    if not os.path.exists(bl):
        log("  downloading ENCODE blacklist")
        _download(cfg["blacklist_url"], bl)
    log("Download complete.")


def _frow(f):
    return dict(accession=f["accession"], href=f["href"], file_size=f.get("file_size", 0),
                md5sum=f.get("md5sum", ""), replicates=",".join(map(str, f.get("biological_replicates", []))))


def _download(url, dest, size=None, md5=None, retries=20, timeout=120):
    """Download with automatic retry and resume (HTTP Range) into dest.part,
    then verify size and md5 before renaming to dest."""
    import hashlib
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if size and have >= size:
            break
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if have and r.status != 206:      # server ignored Range -> start over
                    have = 0
                with open(tmp, "ab" if have else "wb") as out:
                    shutil.copyfileobj(r, out, length=1 << 22)
            if not size or os.path.getsize(tmp) >= size:
                break
        except (OSError, urllib.error.URLError) as e:   # timeouts, resets, HTTP errors
            log(f"    interrupted at {have / 1e9:.2f} GB ({type(e).__name__}: {e}); "
                f"retry {attempt}/{retries} in {min(60, 5 * attempt)}s")
            time.sleep(min(60, 5 * attempt))
    else:
        raise RuntimeError(f"giving up on {url} after {retries} attempts; rerun to resume")
    if size and os.path.getsize(tmp) != size:
        raise RuntimeError(f"{tmp}: size {os.path.getsize(tmp)} != expected {size}; delete it and rerun")
    if md5 and isinstance(md5, str):
        h = hashlib.md5()
        with open(tmp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != md5:
            os.remove(tmp)
            raise RuntimeError(f"md5 mismatch for {dest}; partial file removed, rerun to retry")
    os.replace(tmp, dest)


# =============================================================================
# 2) BINARIZE
# =============================================================================
def cmd_binarize(cfg, args):
    man = pd.read_csv(os.path.join(cfg["dirs"]["raw"], "manifest.tsv"), sep="\t")
    rows = []
    for mark, g in man.groupby("mark", sort=False):
        sig = g[g.role == "signal"].accession.tolist()
        ctl = g[g.role == "control"].accession.drop_duplicates().tolist()
        # ChromHMM pools rows that share a mark; pair each signal with a control
        for i, s in enumerate(sig):
            row = [cfg["cell_type"], mark, f"{s}.bam"]
            if ctl:
                row.append(f"{ctl[i % len(ctl)]}.bam")
            rows.append(row)
    table = os.path.join(cfg["dirs"]["raw"], "cellmarkfiletable.txt")
    with open(table, "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    log(f"cellmarkfiletable -> {table}")
    # restrict chromosome-size file to the chromosomes we use
    sizes = pd.read_csv(cfg["chrom_sizes"], sep="\t", header=None, names=["chrom", "size"])
    sizes = sizes[sizes.chrom.isin(cfg["chromosomes"])]
    sz = os.path.join(cfg["dirs"]["binarized"], "chrom_sizes.used.txt")
    sizes.to_csv(sz, sep="\t", header=False, index=False)
    cmd = java_cmd(cfg) + ["BinarizeBam", "-b", str(cfg["bin_size"]),
                           sz, cfg["dirs"]["raw"], table, cfg["dirs"]["binarized"]]
    log("Running: " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    log("BinarizeBam finished.")


# =============================================================================
# 3) MASK BLACKLIST
# =============================================================================
def cmd_mask(cfg, args):
    bl_path = args.blacklist or os.path.join(cfg["dirs"]["raw"], "blacklist.bed.gz")
    bl = pd.read_csv(bl_path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"],
                     comment="#")
    bs = cfg["bin_size"]
    tot = masked_tot = 0
    for chrom, f in binarized_files(cfg["dirs"]["binarized"]).items():
        if chrom not in cfg["chromosomes"]:
            continue
        with open_any(f) as fh:
            cell = fh.readline().split("\t")[0]
        marks, _, X = read_binarized(f)
        mask = np.zeros(len(X), bool)
        for _, r in bl[bl.chrom == chrom].iterrows():
            mask[r.start // bs: min(len(X), (r.end - 1) // bs + 1)] = True
        X[mask, :] = 2
        out = os.path.join(cfg["dirs"]["masked"], f"{cell}_{chrom}_binary.txt")
        write_binarized(out, cell, chrom, marks, X)
        tot += len(X)
        masked_tot += mask.sum()
        log(f"  {chrom}: {len(X):,} bins, {mask.sum():,} masked")
    log(f"Total {tot:,} bins; {masked_tot:,} blacklisted -> {tot - masked_tot:,} usable bins")


# =============================================================================
# 4) SWEEP
# =============================================================================
def train_file_list(cfg) -> str:
    files = binarized_files(cfg["dirs"]["masked"])
    train = [os.path.basename(f) for c, f in files.items()
             if c in cfg["chromosomes"] and c not in cfg["heldout_chromosomes"]]
    if not train:
        sys.exit("No training files found in " + cfg["dirs"]["masked"])
    missing = [c for c in cfg["heldout_chromosomes"] if c not in files]
    if missing:
        log(f"WARNING: held-out chromosomes not found: {missing}")
    path = os.path.join(cfg["dirs"]["runs"], "train_files.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(train) + "\n")
    return path


def learn_one(cfg, K, delta, maxiter, init, seed, flist, outroot, extra=None) -> str:
    name = run_name(K, delta, maxiter, init, seed)
    out = os.path.join(outroot, name)
    done = os.path.join(out, "DONE")
    if os.path.exists(done):
        return f"{name}: already done"
    os.makedirs(out, exist_ok=True)
    cmd = java_cmd(cfg) + ["LearnModel", "-p", str(cfg["threads_per_job"]),
                           "-b", str(cfg["bin_size"]), "-d", str(delta), "-r", str(maxiter),
                           "-init", init, "-nobrowser", "-noenrich", "-noautoopen"]
    if init == "random":
        cmd += ["-s", str(seed)]
    if flist:
        cmd += ["-f", flist]
    cmd += (extra or []) + [cfg["dirs"]["masked"], out, str(K), cfg["assembly"]]
    t0 = time.time()
    with open(os.path.join(out, "chromhmm.log"), "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        return f"{name}: FAILED (see {out}/chromhmm.log)"
    with open(done, "w") as fh:
        json.dump(dict(seconds=time.time() - t0, cmd=cmd), fh)
    return f"{name}: finished in {(time.time() - t0) / 60:.1f} min"


def cmd_sweep(cfg, args):
    flist = train_file_list(cfg)
    grid = []
    for K, d in itertools.product(args.K, args.delta):
        if args.init_information:
            grid.append((K, d, args.maxiter, "information", -1))
        for s in args.seeds:
            grid.append((K, d, args.maxiter, "random", s))
    log(f"{len(grid)} LearnModel runs, {cfg['parallel_jobs']} at a time "
        f"x {cfg['threads_per_job']} threads")
    with ThreadPoolExecutor(cfg["parallel_jobs"]) as ex:
        futs = [ex.submit(learn_one, cfg, *g, flist, cfg["dirs"]["runs"]) for g in grid]
        for f in as_completed(futs):
            log("  " + f.result())


# =============================================================================
# 5) EVALUATE
# =============================================================================
def load_heldout(cfg):
    files = binarized_files(cfg["dirs"]["masked"])
    data = {}
    for c in cfg["heldout_chromosomes"]:
        if c in files:
            marks, _, X = read_binarized(files[c])
            data[c] = (marks, X)
    if not data:
        sys.exit("No held-out chromosome files found.")
    return data


def n_observed_bins(cfg, train=True) -> int:
    cache = os.path.join(cfg["dirs"]["results"], "bin_counts.json")
    if os.path.exists(cache):
        c = json.load(open(cache))
    else:
        c = {"train": 0, "heldout": 0}
        for chrom, f in binarized_files(cfg["dirs"]["masked"]).items():
            if chrom not in cfg["chromosomes"]:
                continue
            _, _, X = read_binarized(f)
            n = int((X != 2).any(1).sum())
            c["heldout" if chrom in cfg["heldout_chromosomes"] else "train"] += n
        json.dump(c, open(cache, "w"))
    return c["train" if train else "heldout"]


def cmd_evaluate(cfg, args):
    res_dir = cfg["dirs"]["results"]
    cache_path = os.path.join(res_dir, "metrics.csv")
    old = pd.read_csv(cache_path) if (os.path.exists(cache_path) and not args.force) else pd.DataFrame()
    done_runs = set(old.run) if len(old) else set()
    heldout = None
    n_train = n_observed_bins(cfg, True)
    n_held = n_observed_bins(cfg, False)
    rows, labels_rows = [], []
    for rdir in sorted(glob.glob(os.path.join(cfg["dirs"]["runs"], "K*"))):
        name = os.path.basename(rdir)
        meta = parse_run_name(name)
        if meta is None or not os.path.exists(os.path.join(rdir, "DONE")) or name in done_runs:
            continue
        mfiles = glob.glob(os.path.join(rdir, "model_*.txt"))
        if not mfiles:
            continue
        model = read_model(mfiles[0])
        traj = parse_chromhmm_log(os.path.join(rdir, "chromhmm.log"))
        traj.to_csv(os.path.join(rdir, "ll_trajectory.csv"), index=False)
        if heldout is None:
            heldout = load_heldout(cfg)
        t0 = time.time()
        hll = 0.0
        for chrom, (marks, X) in heldout.items():
            if marks != model["marks"]:
                order = [marks.index(m) for m in model["marks"]]
                X = X[:, order]
            hll += forward_loglik(X, model)
        train_ll = model["train_ll"] if np.isfinite(model["train_ll"]) else (
            traj.loglik.iloc[-1] if len(traj) else np.nan)
        iters = model["iterations"] if model["iterations"] > 0 else len(traj)
        secs = json.load(open(os.path.join(rdir, "DONE"))).get("seconds", np.nan)
        k = count_params(model["K"], model["M"])
        labs = label_model(model, cfg["emission_high"])
        canon = [l for l in labs if l not in ("Weak/other",)]
        rows.append(dict(
            run=name, **meta, train_ll=train_ll, train_ll_per_bin=train_ll / n_train,
            heldout_ll=hll, heldout_ll_per_bin=hll / n_held, iterations=iters,
            hit_maxiter=iters >= meta["maxiter"], minutes=secs / 60, n_params=k,
            bic=-2 * train_ll + k * math.log(n_train),
            min_state_distance=emission_redundancy(model["E"]),
            n_distinct_labels=len(set(canon)), frac_labeled=len(canon) / model["K"],
            n_duplicate_labels=len(canon) - len(set(canon)),
            model_file=mfiles[0]))
        for s, l in enumerate(labs):
            labels_rows.append(dict(run=name, state=s + 1, label=l,
                                    **dict(zip(model["marks"], model["E"][s].round(3)))))
        log(f"  {name}: train LL {train_ll:.4g}, held-out LL/bin {hll / n_held:.5f}, "
            f"{iters} iters ({time.time() - t0:.1f}s eval)")
    new = pd.DataFrame(rows)
    met = pd.concat([old, new], ignore_index=True) if len(new) else old
    if not len(met):
        sys.exit("No finished runs to evaluate.")
    met = add_stability(met)
    met.to_csv(cache_path, index=False)
    lab_path = os.path.join(res_dir, "state_labels.csv")
    if labels_rows:
        lab_old = pd.read_csv(lab_path) if (os.path.exists(lab_path) and not args.force) else pd.DataFrame()
        pd.concat([lab_old, pd.DataFrame(labels_rows)], ignore_index=True).to_csv(lab_path, index=False)
    log(f"Metrics for {len(met)} runs -> {cache_path}")
    print(summary_table(met).to_string(index=False))


def add_stability(met: pd.DataFrame) -> pd.DataFrame:
    """Within each (K, delta, maxiter) group: distance of every restart's emissions to the
    best restart (by training LL) after optimal state matching."""
    met = met.copy()
    met["emission_dist_to_best"] = np.nan
    met["is_best_restart"] = False
    for _, g in met.groupby(["K", "delta", "maxiter"]):
        best = g.train_ll.idxmax()
        met.loc[best, "is_best_restart"] = True
        Eb = read_model(met.loc[best, "model_file"])["E"]
        for i in g.index:
            met.loc[i, "emission_dist_to_best"] = match_states(Eb, read_model(met.loc[i, "model_file"])["E"])[1]
    return met


def summary_table(met: pd.DataFrame) -> pd.DataFrame:
    g = met.groupby(["K", "delta", "maxiter"])
    best = met[met.is_best_restart].set_index(["K", "delta", "maxiter"])
    out = pd.DataFrame({
        "restarts": g.size(),
        "best_train_ll": g.train_ll.max(),
        "heldout_ll_bin_of_best": best.heldout_ll_per_bin,
        "heldout_ll_bin_sd": g.heldout_ll_per_bin.std(),
        "bic_of_best": best.bic,
        "mean_iters": g.iterations.mean(),
        "mean_min": g.minutes.mean(),
        "restart_instability": g.emission_dist_to_best.apply(lambda s: s[s > 0].mean() if (s > 0).any() else 0),
        "min_state_dist": best.min_state_distance,
        "distinct_labels": best.n_distinct_labels,
        "dup_labels": best.n_duplicate_labels,
    }).reset_index()
    return out.round(5)


# =============================================================================
# 6) REPORT
# =============================================================================
def cmd_report(cfg, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = cfg["dirs"]["results"]
    fig_dir = os.path.join(res, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    met = pd.read_csv(os.path.join(res, "metrics.csv"))
    summ = summary_table(met)
    summ.to_csv(os.path.join(res, "summary_by_setting.csv"), index=False)
    figs = []

    def save(fig, name, caption):
        p = os.path.join(fig_dir, name)
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        figs.append((name, caption))

    # ---- K selection ------------------------------------------------------
    ref_delta = args.delta if args.delta is not None else met.delta.mode().iloc[0]
    ref_iter = met[met.delta == ref_delta].maxiter.mode().iloc[0]
    mk = met[(met.delta == ref_delta) & (met.maxiter == ref_iter)]
    bestk = mk[mk.is_best_restart].sort_values("K")
    if mk.K.nunique() > 1:
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].scatter(mk.K, mk.heldout_ll_per_bin, s=12, c="0.6", label="each restart")
        ax[0].plot(bestk.K, bestk.heldout_ll_per_bin, "o-", c="C0", label="best restart (train LL)")
        ax[0].set(xlabel="K (states)", ylabel="held-out log-likelihood / bin",
                  title="Held-out likelihood (primary metric)")
        ax[0].legend(fontsize=8)
        gain = np.diff(bestk.heldout_ll_per_bin.values)
        ax[1].bar(bestk.K.values[1:], gain, color="C1")
        ax[1].set(xlabel="K", ylabel="Δ held-out LL / bin vs previous K",
                  title="Marginal gain from adding states")
        ax[2].plot(bestk.K, bestk.bic, "o-", c="C2")
        ax[2].set(xlabel="K", ylabel="BIC (training)", title="BIC (lower = better)")
        save(fig, "K_selection_likelihood.png",
             f"Choosing K (d={ref_delta:g}, r={ref_iter}). Look for the elbow where the held-out "
             "gain flattens; BIC on ~14M bins penalises weakly and usually keeps decreasing.")

        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        ax[0].plot(bestk.K, bestk.min_state_distance, "o-")
        ax[0].set(xlabel="K", ylabel="min mean |ΔE| between two states",
                  title="State redundancy (low = near-duplicate states)")
        ax[1].plot(bestk.K, bestk.n_distinct_labels, "o-", label="distinct biological labels")
        ax[1].plot(bestk.K, bestk.n_duplicate_labels, "s--", label="states sharing a label")
        ax[1].set(xlabel="K", title="Biological interpretability")
        ax[1].legend(fontsize=8)
        inst = mk.groupby("K").emission_dist_to_best.apply(lambda s: s[s > 0].mean() if (s > 0).any() else 0)
        ax[2].plot(inst.index, inst.values, "o-", c="C3")
        ax[2].set(xlabel="K", ylabel="mean |ΔE| of restarts vs best",
                  title="Restart instability (higher = more local optima)")
        save(fig, "K_selection_interpretability.png",
             "Too-large K shows near-duplicate states, repeated labels and unstable restarts.")
        figs_k_corr(cfg, bestk, fig_dir, figs, plt)

    # ---- restarts ---------------------------------------------------------
    for (K, d, r), g in met[met.init == "random"].groupby(["K", "delta", "maxiter"]):
        if len(g) < 4:
            continue
        rng = np.random.default_rng(0)
        tl, hl = g.train_ll.values, g.heldout_ll_per_bin.values
        ns = np.arange(1, len(g) + 1)
        curve_t, curve_h, lo, hi = [], [], [], []
        for n in ns:
            draws = [rng.choice(len(g), n, replace=False) for _ in range(500)]
            bi = [d_[np.argmax(tl[d_])] for d_ in draws]
            curve_t.append(np.mean(tl[bi]))
            hv = hl[bi]
            curve_h.append(hv.mean())
            lo.append(np.percentile(hv, 5))
            hi.append(np.percentile(hv, 95))
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(ns, curve_t, "o-")
        ax[0].set(xlabel="number of restarts n", ylabel="E[best training LL]",
                  title=f"K={K}, d={d:g}: best-of-n training LL")
        ax[1].plot(ns, curve_h, "o-", c="C1")
        ax[1].fill_between(ns, lo, hi, alpha=0.25, color="C1")
        ax[1].set(xlabel="number of restarts n", ylabel="held-out LL/bin of selected model",
                  title="Held-out LL (5-95% band)")
        save(fig, f"restarts_K{K}_d{d:g}.png",
             f"Effect of the number of random restarts (K={K}, {len(g)} seeds, bootstrap). "
             "Choose n where the curve plateaus and the band narrows.")

    # ---- convergence threshold -------------------------------------------
    for K, g in met.groupby("K"):
        if g.delta.nunique() < 2:
            continue
        s = g.groupby("delta").agg(h=("heldout_ll_per_bin", "mean"), hs=("heldout_ll_per_bin", "std"),
                                   it=("iterations", "mean"), mn=("minutes", "mean"),
                                   inst=("emission_dist_to_best", "mean")).reset_index()
        fig, ax = plt.subplots(1, 4, figsize=(17, 4))
        ax[0].errorbar(s.delta, s.h, yerr=s.hs.fillna(0), fmt="o-")
        ax[0].set(xscale="log", xlabel="convergence threshold -d", ylabel="held-out LL / bin",
                  title=f"K={K}: accuracy vs threshold")
        ax[1].plot(s.delta, s.it, "o-", c="C1")
        ax[1].set(xscale="log", xlabel="-d", ylabel="iterations", title="Iterations used")
        ax[2].plot(s.delta, s.mn, "o-", c="C2")
        ax[2].set(xscale="log", xlabel="-d", ylabel="minutes / run", title="Run time")
        for dd, gg in g.groupby("delta"):
            tr = pd.read_csv(os.path.join(os.path.dirname(gg[gg.is_best_restart].model_file.iloc[0]),
                                          "ll_trajectory.csv"))
            if len(tr):
                ax[3].plot(tr.iteration, tr.loglik, label=f"d={dd:g}")
        ax[3].set(xlabel="iteration", ylabel="training LL", title="EM trajectories (best restart)")
        ax[3].legend(fontsize=7)
        save(fig, f"convergence_K{K}.png",
             f"Convergence threshold at K={K}: choose the largest -d whose held-out LL is "
             "indistinguishable from the smallest -d (saves time without losing accuracy). "
             "Runs that hit -r (max iterations) never reached the threshold.")

    # ---- emission heatmaps of best model per K ----------------------------
    for _, row in bestk.iterrows():
        m = read_model(row.model_file)
        labs = label_model(m, cfg["emission_high"])
        order = sorted(range(m["K"]), key=lambda k: (LABEL_ORDER.index(labs[k]), -m["E"][k].sum()))
        fig, ax = plt.subplots(figsize=(1 + 0.55 * m["M"], 0.8 + 0.38 * m["K"]))
        im = ax.imshow(m["E"][order], cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(m["M"]), m["marks"], rotation=60, ha="right")
        ax.set_yticks(range(m["K"]), [f"{k + 1}: {labs[k]}" for k in order], fontsize=8)
        for i, k in enumerate(order):
            for j in range(m["M"]):
                ax.text(j, i, f"{m['E'][k, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if m["E"][k, j] > 0.6 else "black")
        fig.colorbar(im, ax=ax, label="emission P(mark present)")
        ax.set_title(f"K={int(row.K)} emissions (best restart, d={row.delta:g})")
        save(fig, f"emissions_K{int(row.K)}.png",
             f"K={int(row.K)}: emission matrix with rule-based labels. Compare with known "
             "combinations (e.g. H3K4me3+H3K27me3 = bivalent promoters, abundant in hESC).")

    write_html(res, summ, figs)
    log(f"Report -> {os.path.join(res, 'report.html')}")


def figs_k_corr(cfg, bestk, fig_dir, figs, plt):
    """ChromHMM CompareModels-style plot: for each state of the largest-K model, the max
    correlation of its emission vector with any state in each smaller model."""
    models = {int(r.K): read_model(r.model_file) for _, r in bestk.iterrows()}
    Kmax = max(models)
    ref = models[Kmax]
    labs = label_model(ref, cfg["emission_high"])
    Ks = sorted(models)
    C = np.zeros((Kmax, len(Ks)))
    for j, K in enumerate(Ks):
        for s in range(Kmax):
            a = ref["E"][s]
            C[s, j] = max(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
                          for b in models[K]["E"])
    fig, ax = plt.subplots(figsize=(1.5 + 0.5 * len(Ks), 0.8 + 0.35 * Kmax))
    im = ax.imshow(C, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(Ks)), Ks)
    ax.set_yticks(range(Kmax), [f"{s + 1}: {labs[s]}" for s in range(Kmax)], fontsize=8)
    ax.set(xlabel="K of compared model", title=f"Recovery of K={Kmax} states by smaller models")
    fig.colorbar(im, ax=ax, label="max emission correlation")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "K_state_recovery.png"), dpi=130)
    plt.close(fig)
    figs.append(("K_state_recovery.png",
                 "When every state of the large model is already captured (corr > ~0.9) by a smaller "
                 "K, the extra states add little; choose the smallest K that recovers all "
                 "biologically distinct states."))


def write_html(res, summ, figs):
    parts = ["<html><head><meta charset='utf-8'><title>ChromHMM parameter selection</title>",
             "<style>body{font-family:sans-serif;max-width:1200px;margin:auto;padding:20px}"
             "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:3px 6px}"
             "img{max-width:100%;border:1px solid #eee}</style></head><body>",
             "<h1>ChromHMM parameter selection</h1>",
             "<h2>Summary per setting</h2>", summ.to_html(index=False)]
    for name, cap in figs:
        parts += [f"<h3>{name}</h3><p>{cap}</p><img src='figures/{name}'>"]
    parts.append("</body></html>")
    with open(os.path.join(res, "report.html"), "w") as fh:
        fh.write("\n".join(parts))


# =============================================================================
# 7) FINAL MODEL
# =============================================================================
def cmd_final(cfg, args):
    root = cfg["dirs"]["final"]
    grid = [(args.K, args.delta, args.maxiter, "random", s) for s in range(1, args.restarts + 1)]
    log(f"Final: K={args.K}, d={args.delta}, r={args.maxiter}, {args.restarts} restarts, all chromosomes")
    with ThreadPoolExecutor(cfg["parallel_jobs"]) as ex:
        for f in as_completed([ex.submit(learn_one, cfg, *g, None, root) for g in grid]):
            log("  " + f.result())
    best, best_ll = None, -np.inf
    for g in grid:
        d = os.path.join(root, run_name(*g))
        mf = glob.glob(os.path.join(d, "model_*.txt"))
        if mf:
            ll = read_model(mf[0])["train_ll"]
            log(f"  {os.path.basename(d)}: train LL {ll:.6g}")
            if ll > best_ll:
                best, best_ll = d, ll
    if best is None:
        sys.exit("No final run succeeded.")
    link = os.path.join(root, "BEST")
    if os.path.islink(link) or os.path.exists(link):
        os.remove(link)
    os.symlink(os.path.basename(best), link)
    log(f"Best restart: {best} (train LL {best_ll:.6g})  -> {link}")
    seg = glob.glob(os.path.join(best, "*_segments.bed"))
    model = read_model(glob.glob(os.path.join(best, "model_*.txt"))[0])
    labs = label_model(model, cfg["emission_high"])
    pd.DataFrame(model["E"], columns=model["marks"]).assign(state=range(1, model["K"] + 1), label=labs) \
        .to_csv(os.path.join(best, "state_labels.csv"), index=False)
    coords = os.path.join(cfg["chromhmm_dir"], "COORDS", cfg["assembly"])
    anchor = os.path.join(cfg["chromhmm_dir"], "ANCHORFILES", cfg["assembly"], f"RefSeqTSS.{cfg['assembly']}.txt.gz")
    for s in seg:
        pre = s.replace("_segments.bed", "")
        steps = [(["OverlapEnrichment", s, coords, pre + "_overlap"], os.path.isdir(coords)),
                 (["NeighborhoodEnrichment", s, anchor, pre + "_RefSeqTSS_neighborhood"], os.path.exists(anchor)),
                 (["MakeBrowserFiles", s, f"{cfg['cell_type']}_K{args.K}", pre], True)]
        for c, ok in steps:
            if not ok:
                log(f"  skipping {c[0]} (annotation files not found)")
                continue
            log("  running " + c[0])
            subprocess.run(java_cmd(cfg) + c, check=False)
    log("Done. Inspect *_overlap.png (enrichment at TSS, CpG islands, exons, ...) to confirm state labels.")


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="ENCODE manifest + BAM download")
    p.add_argument("--dry-run", action="store_true", help="only write the manifest")
    sub.add_parser("binarize", help="ChromHMM BinarizeBam")
    p = sub.add_parser("mask", help="mask ENCODE blacklist bins as missing (2)")
    p.add_argument("--blacklist", help="BED(.gz) path (default data/raw/blacklist.bed.gz)")
    p.add_argument("--n-chrom", type=int, default=6)
    p.add_argument("--bins", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("sweep", help="LearnModel over a parameter grid")
    p.add_argument("--K", type=int, nargs="+", required=True, help="numbers of states")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3],
                   help="random-init seeds (one run = one restart)")
    p.add_argument("--delta", type=float, nargs="+", default=[0.001], help="convergence thresholds (-d)")
    p.add_argument("--maxiter", type=int, default=200, help="max EM iterations (-r)")
    p.add_argument("--init-information", action="store_true",
                   help="also run ChromHMM's deterministic 'information' initialisation")

    p = sub.add_parser("evaluate", help="compute metrics for finished runs")
    p.add_argument("--force", action="store_true", help="recompute all runs")
    p = sub.add_parser("report", help="figures + HTML report")
    p.add_argument("--delta", type=float, default=None, help="-d used for the K-selection plots")

    p = sub.add_parser("final", help="train chosen model on all chromosomes")
    p.add_argument("--K", type=int, required=True)
    p.add_argument("--delta", type=float, default=0.001)
    p.add_argument("--maxiter", type=int, default=200)
    p.add_argument("--restarts", type=int, default=5)

    args = ap.parse_args()
    cfg = load_config(args.config)
    if not HAVE_NUMBA and args.cmd == "evaluate":
        log("numba not installed: held-out likelihood will be slow (pip install numba)")
    {"download": cmd_download, "binarize": cmd_binarize, "mask": cmd_mask,
     "sweep": cmd_sweep, "evaluate": cmd_evaluate, "report": cmd_report, "final": cmd_final}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
