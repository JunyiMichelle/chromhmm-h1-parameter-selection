#!/usr/bin/env python3
"""
stats.py -- significance tests for the ChromHMM parameter search (needs results/metrics.csv).

  K   : paired block bootstrap (95% CI) + paired block permutation test between adjacent K
        (best restart per K), and Kruskal-Wallis across K (restarts as replicates)
  -d  : paired block permutation test of each threshold vs the smallest (paired by seed
        and block), and Kruskal-Wallis across -d

Held-out log-likelihood is split into blocks with one forward pass per held-out chromosome
(each bin contributes log P(x_t | x_1..t-1); block LL = sum over its bins).

Example:
  python3 stats.py --heldout chr8 chr17 --block-kb 100 --d-K 10 --d-maxiter 500
"""
import argparse, glob, math, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
try:
    from numba import njit
except ImportError:                                   # works without numba, just slower
    njit = lambda f: f

p = argparse.ArgumentParser()
p.add_argument("--metrics", default="results/metrics.csv")
p.add_argument("--data", default="data/masked", help="masked binarized files")
p.add_argument("--heldout", nargs="+", default=["chr8", "chr17"])
p.add_argument("--bin", type=int, default=200)
p.add_argument("--block-kb", type=float, default=100)
p.add_argument("--K-delta", type=float, default=0.001, help="-d of the K sweep")
p.add_argument("--K-maxiter", type=int, default=200, help="-r of the K sweep")
p.add_argument("--d-K", type=int, default=10, help="K of the threshold sweep")
p.add_argument("--d-maxiter", type=int, default=500, help="-r of the threshold sweep")
p.add_argument("--n-boot", type=int, default=2000)
p.add_argument("--n-perm", type=int, default=10000)
p.add_argument("--out", default="results/stats_simple")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(1)


# ---------------- model, data, per-block held-out log-likelihood ----------------
def read_model(path):
    lines = open(path).read().splitlines()
    K, M = map(int, lines[0].split()[:2])
    pi, A, E = np.zeros(K), np.zeros((K, K)), np.zeros((K, M))
    for l in lines[1:]:
        f = l.split("\t")
        if f[0] == "probinit": pi[int(f[1]) - 1] = float(f[2])
        elif f[0] == "transitionprobs": A[int(f[1]) - 1, int(f[2]) - 1] = float(f[3])
        elif f[0] == "emissionprobs" and f[-2] == "1": E[int(f[-5]) - 1, int(f[-4])] = float(f[-1])
    return pi, A, E


@njit
def forward_terms(logB, pi, A):                       # scaled forward: log P(x_t | x_1..t-1)
    N, K = logB.shape
    out, alpha = np.empty(N), pi.copy()
    for t in range(N):
        if t > 0:
            alpha = alpha @ A
        m = logB[t].max()
        alpha = alpha * np.exp(logB[t] - m)
        s = alpha.sum()
        out[t] = math.log(s) + m
        alpha = alpha / s
    return out


X = {}
for c in a.heldout:                                   # binarized: 2 header lines, then 0/1/2
    f = glob.glob(os.path.join(a.data, f"*_{c}_binary.txt*"))[0]
    X[c] = pd.read_csv(f, sep="\t", skiprows=2, header=None).to_numpy(np.int8)
bs = int(a.block_kb * 1000 / a.bin)
blocks = lambda v: np.add.reduceat(v, np.arange(0, len(v), bs))
n_obs = np.concatenate([blocks((x != 2).any(1).astype(float)) for x in X.values()])
n_len = np.concatenate([blocks(np.ones(len(x))) for x in X.values()])
keep = n_obs >= 0.5 * n_len                          # drop blocks that are mostly blacklisted
n_obs = n_obs[keep]

cache = {}
def block_ll(model_file):
    if model_file not in cache:
        pi, A, E = read_model(model_file)
        P = np.clip(E, 1e-10, 1 - 1e-10)
        pi = np.clip(pi, 1e-10, None); pi /= pi.sum()
        A = np.clip(A, 1e-10, None); A /= A.sum(1, keepdims=True)
        out = []
        for x in X.values():
            logB = (x == 1) @ np.log(P).T + (x == 0) @ np.log(1 - P).T
            out.append(blocks(forward_terms(logB.astype(float), pi, A)))
        cache[model_file] = np.concatenate(out)[keep]
    return cache[model_file]


# ---------------- tests ----------------
def bootstrap_ci(diff):
    idx = rng.integers(0, len(diff), (a.n_boot, len(diff)))
    b = diff[idx].sum(1) / n_obs[idx].sum(1)
    return np.percentile(b, [2.5, 97.5])

def permutation_p(diff):                              # two-sided sign-flip test over blocks
    obs, hits = abs(diff.sum()), 0
    for i in range(0, a.n_perm, 500):
        s = rng.choice([-1, 1], (min(500, a.n_perm - i), len(diff)))
        hits += (np.abs((s * diff).sum(1)) >= obs - 1e-12).sum()
    return (hits + 1) / (a.n_perm + 1)

def holm(p):
    p = np.asarray(p); o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(adj); out[o] = adj
    return out

star = lambda p: "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
m = pd.read_csv(a.metrics)

# K: adjacent pairs of best restarts
fk = m[np.isclose(m.delta, a.K_delta) & (m.maxiter == a.K_maxiter)]
best = fk[fk.is_best_restart].sort_values("K").set_index("K")
Ks = best.index.to_numpy()
rows = []
for k0, k1 in zip(Ks[:-1], Ks[1:]):
    diff = block_ll(best.loc[k1, "model_file"]) - block_ll(best.loc[k0, "model_file"])
    lo, hi = bootstrap_ci(diff)
    rows.append(dict(K_from=k0, K_to=k1, delta_ll_per_bin=diff.sum() / n_obs.sum(),
                     ci_low=lo, ci_high=hi, p_perm=permutation_p(diff),
                     frac_blocks_improved=(diff > 0).mean()))
kt = pd.DataFrame(rows); kt["p_holm"] = holm(kt.p_perm)
kw_K = stats.kruskal(*[g.heldout_ll_per_bin for _, g in fk.groupby("K")])

# -d: each threshold vs the smallest, paired by seed and block
fd = m[(m.K == a.d_K) & (m.maxiter == a.d_maxiter)]
ref_d = fd.delta.min()
ref = fd[fd.delta == ref_d].set_index("seed")
rows = []
for d, g in fd[fd.delta != ref_d].groupby("delta"):
    g = g[g.seed.isin(ref.index)].set_index("seed")
    diff = np.mean([block_ll(g.loc[s, "model_file"]) - block_ll(ref.loc[s, "model_file"]) for s in g.index], 0)
    rows.append(dict(delta=d, n_seeds=len(g), delta_ll_per_bin=diff.sum() / n_obs.sum(),
                     p_perm=permutation_p(diff), mean_iterations=g.iterations.mean()))
dt = pd.DataFrame(rows); dt["p_holm"] = holm(dt.p_perm)
kw_d = stats.kruskal(*[g.heldout_ll_per_bin for _, g in fd.groupby("delta")])

kt.to_csv(f"{a.out}/K_tests.csv", index=False)
dt.to_csv(f"{a.out}/delta_tests.csv", index=False)
print(f"{len(n_obs)} blocks of {a.block_kb:g} kb, {int(n_obs.sum()):,} observed bins")
print(f"Kruskal-Wallis across K:  H = {kw_K.statistic:.2f}, p = {kw_K.pvalue:.3g}")
print(kt.round(5).to_string(index=False))
print(f"\nKruskal-Wallis across -d: H = {kw_d.statistic:.2f}, p = {kw_d.pvalue:.3g}  (reference -d = {ref_d:g})")
print(dt.round(5).to_string(index=False))

# ---------------- figures ----------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].scatter(fk.K, fk.heldout_ll_per_bin, s=12, c="0.6", label="each restart")
ax[0].plot(Ks, best.heldout_ll_per_bin, "o-", label="best restart")
ax[0].set(xlabel="K", ylabel="held-out log-likelihood per bin",
          title=f"Kruskal-Wallis across K: H = {kw_K.statistic:.1f}, p = {kw_K.pvalue:.2g}")
ax[0].legend(fontsize=8)
y = kt.delta_ll_per_bin
ax[1].errorbar(kt.K_to, y, yerr=[y - kt.ci_low, kt.ci_high - y], fmt="o", capsize=3)
for x, yy, hi, pv in zip(kt.K_to, y, kt.ci_high, kt.p_holm):
    ax[1].text(x, max(yy, hi), star(pv), ha="center", va="bottom", fontsize=8)
ax[1].axhline(0, c="k", lw=0.8)
ax[1].set(xlabel="K (vs previous K)", ylabel="Δ held-out log-likelihood per bin",
          title=f"Paired block bootstrap 95% CI ({a.block_kb:g} kb blocks)\nstars: Holm-corrected permutation p")
fig.tight_layout(); fig.savefig(f"{a.out}/K_tests.png", dpi=300)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].scatter(fd.delta, fd.heldout_ll_per_bin, s=14)
ax[0].set(xscale="log", xlabel="convergence threshold (-d)", ylabel="held-out log-likelihood per bin",
          title=f"Kruskal-Wallis across -d: H = {kw_d.statistic:.1f}, p = {kw_d.pvalue:.2g}")
ax[1].plot(dt.delta, dt.delta_ll_per_bin, "o-")
for x, yy, pv in zip(dt.delta, dt.delta_ll_per_bin, dt.p_holm):
    ax[1].text(x, yy, " " + star(pv), ha="left", va="bottom", fontsize=8)
ax[1].axhline(0, c="k", lw=0.8)
ax[1].set(xscale="log", xlabel="convergence threshold (-d)",
          ylabel=f"Δ held-out LL per bin vs -d = {ref_d:g}",
          title="Paired block permutation test (paired by seed)\nstars: Holm-corrected p")
fig.tight_layout(); fig.savefig(f"{a.out}/delta_tests.png", dpi=300)
print(f"\nTables and figures -> {a.out}/")
