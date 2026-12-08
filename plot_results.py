import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr
import os
import numpy as np

MIN_GAIN=0.01

df=pd.read_csv("results/metrics.csv")
df1 = df[(df["delta"] == 0.001) & (df["maxiter"] == 200)] 
best = df1[df1["is_best_restart"]].sort_values("K").reset_index(drop=True)        # one row per K

Ks = best["K"].to_numpy()
ll = best["heldout_ll_per_bin"].to_numpy()
train=best["train_ll_per_bin"].to_numpy()


#Select K
K=0
count=0
for i in range(1,len(Ks)+1):
    gain=(ll[i] - ll[i - 1]) / abs(ll[i - 1]) / (Ks[i] - Ks[i - 1])
    if gain<MIN_GAIN:
        count+=1
        if count==2:
            K=Ks[i]-4
            break
    else:
        count=0

plt.plot(Ks,ll,label="heldout")
plt.plot(Ks,train,label="training")
plt.axvline(K,color="r",ls="--")
plt.xlabel("K")
plt.ylabel("log likelihood per bin")
plt.xticks(Ks)
plt.legend()
plt.savefig("results/select_K.png")
plt.show()

##Restart affect/convergence threshold
df2 = df[(df["K"] == 10) & (df["maxiter"] == 500)].sort_values("delta")
df2 = df2[df2["seed"].isin([1, 10, 100])]
conv=df2["delta"].to_numpy()
ll = df2["heldout_ll_per_bin"].to_numpy()
best = df2[df2["is_best_restart"]]
best_restart=best["seed"].to_numpy()
print(best_restart)
best_conv=best["delta"].to_numpy()
ll_best = best["heldout_ll_per_bin"].to_numpy()

fig, ax = plt.subplots(1, 2, figsize=(10, 5))

# held-out
ax[0].scatter(conv, ll, s=15, label="each restart")
ax[0].plot(best_conv, ll_best, "o-", color="r", label="best restart")
ax[0].set(title="Held-out", ylabel="log-likelihood per bin")

# iterations (filled = stopped by the threshold, open = hit the 500-iteration limit)

hit = df2["hit_maxiter"].astype(bool)
ax[1].scatter(df2.loc[~hit, "delta"], df2.loc[~hit, "iterations"], color="k", s=15, label="stopped by threshold")
ax[1].scatter(df2.loc[hit, "delta"], df2.loc[hit, "iterations"], facecolor="none", edgecolor="k", s=25,
              label="hit max iterations")
ax[1].axhline(500, ls="--", color="0.6")
ax[1].set(title="EM iterations", ylabel="iterations")

for a in ax:
    a.set_xscale("log")
    a.set_xlabel("convergence threshold (-d)")
    a.legend(fontsize=8)

fig.suptitle("K = 10, max iterations = 500")
fig.tight_layout()
plt.savefig("results/convergence_threshold.png")
plt.show()

d = df[(df.K == 10) & (df.delta == 10) & (df.maxiter == 500)].sort_values("iterations")
# converged reference for the same seeds (smallest threshold), if those runs exist
ref = df[(df.K == 10) & (df.maxiter == 500)]
ref = ref[ref.delta == ref.delta.min()].set_index("seed")["heldout_ll_per_bin"]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

# (a) held-out likelihood vs iterations at which training stopped
ax[0].scatter(d.iterations, d.heldout_ll_per_bin, color="C0", s=30, zorder=3)
for _, r in d.iterrows():
    ax[0].annotate(f"s{int(r.seed)}", (r.iterations, r.heldout_ll_per_bin),
                   textcoords="offset points", xytext=(4, 3), fontsize=7)
    if r.seed in ref.index and ref[r.seed] != r.heldout_ll_per_bin:   # arrow to converged value
        ax[0].annotate("", xy=(500, ref[r.seed]), xytext=(r.iterations, r.heldout_ll_per_bin),
                       arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8))
rho, p = spearmanr(d.iterations, d.heldout_ll_per_bin)
ax[0].set(xlabel="iterations until stop", ylabel="held-out log-likelihood per bin",
          title=f"(a) K={10}, d={10:g}: Spearman ρ = {rho:.2f}, p = {p:.3g} (n = {len(d)})")

# (b) training trajectories: change in training LL per iteration
for _, r in d.iterrows():
    f = os.path.join(os.path.dirname(r.model_file), "ll_trajectory.csv")
    if not os.path.exists(f):
        continue
    t = pd.read_csv(f)
    change = np.diff(t.loglik.values)
    ax[1].plot(t.iteration.values[1:], np.abs(change), lw=0.8,
               color=plt.cm.viridis((r.heldout_ll_per_bin - d.heldout_ll_per_bin.min())
                                    / np.ptp(d.heldout_ll_per_bin)))
ax[1].axhline(10, ls="--", color="r", label=f"threshold = {10:g}")
ax[1].set(yscale="log", xlabel="iteration", ylabel="|change in training LL| per iteration",
          title="(b) Training curves (yellow = best held-out, purple = worst)")
ax[1].legend(fontsize=8)

fig.tight_layout()
plt.savefig("results/heldout_vs_iterations_10.png")
plt.show()

#label state
import matplotlib as mpl

cmap = mpl.colormaps["viridis"]
names = pd.read_csv("final/BEST/state_names.tsv", sep="\t")
state_df = pd.read_csv("final/BEST/state_labels.csv").drop(columns="label")
state_df = state_df.merge(names.rename(columns={"name": "label"}), on="state")
marks = [c for c in state_df.columns if c not in ("state", "label")]   # emission columns
E = state_df[marks].to_numpy()                                        # states x marks
row_names = [f"{s}: {l}" for s, l in zip(state_df["state"], state_df["label"])]

cmap = mpl.colormaps["viridis"]

fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(marks), 0.9 + 0.45 * len(state_df)))
im = ax.imshow(E, cmap=cmap, vmin=0, vmax=1, aspect="auto")

# axis labels
ax.set_xticks(range(len(marks)), marks, rotation=45, ha="right")
ax.set_yticks(range(len(state_df)), row_names)
ax.set_xlabel("histone mark")
ax.set_ylabel("chromatin state")

# grid lines between cells
ax.set_xticks(np.arange(-0.5, len(marks)), minor=True)
ax.set_yticks(np.arange(-0.5, len(state_df)), minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", length=0)

# value in each cell (dark text on light cells, light text on dark cells)
for i in range(E.shape[0]):
    for j in range(E.shape[1]):
        ax.text(j, i, f"{E[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="black" if E[i, j] > 0.6 else "white")

fig.colorbar(im, ax=ax, label="emission probability (mark present)")
ax.set_title("H1 ChromHMM model, K = 10")
fig.tight_layout()
plt.savefig("results/final_emissions_labeled.png", dpi=300)
plt.show()



from matplotlib.patches import Rectangle

# --- read state colours from the browser file --------------------------------
bed = pd.read_csv("final/BEST/H1_10_5_dense.bed", sep="\t", header=None,
                  comment="t", usecols=[3, 8], names=["state", "rgb"], dtype=str)
bed = bed.dropna().drop_duplicates("state")
state_color = {s: tuple(int(c) / 255 for c in rgb.split(",")) for s, rgb in zip(bed.state, bed.rgb)}
print(state_color)            # check: one colour per state

# --- legend -------------------------------------------------------------------
#state_df = pd.read_csv("final/BEST/state_labels.csv")
n = len(state_df)
fig, ax = plt.subplots(figsize=(3.6, 0.32 * n + 0.3))

for i, (s, lab) in enumerate(zip(state_df["state"], state_df["label"])):
    y = n - 1 - i
    face = state_color.get(str(s), (0.86, 0.86, 0.86))
    dark = (0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2]) < 0.5
    ax.add_patch(Rectangle((0, y), 1, 1, facecolor="white", edgecolor="0.6"))
    ax.add_patch(Rectangle((1, y), 7, 1, facecolor=face, edgecolor="0.6"))
    ax.text(0.5, y + 0.5, str(s), ha="center", va="center", fontsize=10)
    ax.text(1.15, y + 0.5, lab, ha="left", va="center", fontsize=10,
            color="white" if dark else "black")

ax.set_xlim(0, 8)
ax.set_ylim(0, n)
ax.set_title("State labels")
ax.axis("off")
fig.tight_layout()
plt.savefig("results/state_legend.png", dpi=300, bbox_inches="tight")
plt.show()


metrics = pd.read_csv("results/metrics.csv")
d = metrics[(metrics.K == 10) & (metrics.maxiter == 500) & (df.seed.isin([1, 10, 100]))].copy()
d["sec_per_iter"] = d.minutes * 60 / d.iterations

tab = d.groupby("delta").agg(
    runs=("run", "count"),
    iterations_mean=("iterations", "mean"),
    iterations_min=("iterations", "min"),
    iterations_max=("iterations", "max"),
    hit_maxiter=("hit_maxiter", "sum"),
    minutes_mean=("minutes", "mean"),
    minutes_sd=("minutes", "std"),
    sec_per_iter=("sec_per_iter", "mean"),
    heldout_best=("heldout_ll_per_bin", "max"),
    heldout_mean=("heldout_ll_per_bin", "mean"),
).sort_index()

ref = tab.index.min()                                     # smallest threshold = reference
tab["time_saved_%"] = 100 * (1 - tab.minutes_mean / tab.loc[ref, "minutes_mean"])
tab["delta_heldout_vs_ref"] = tab.heldout_mean - tab.loc[ref, "heldout_mean"]

pd.set_option("display.width", 200)
print(tab.round({"iterations_mean": 0, "minutes_mean": 1, "minutes_sd": 1, "sec_per_iter": 1,
                 "heldout_best": 4, "heldout_mean": 4, "time_saved_%": 0,
                 "delta_heldout_vs_ref": 4}).to_string())
tab.to_csv("results/runtime_by_threshold.csv")

# compact version for the paper
paper = pd.DataFrame({
    "Threshold (-d)": [f"{x:g}" for x in tab.index],
    "Iterations, mean (range)": [f"{m:.0f} ({lo}-{hi})" for m, lo, hi in
                                 zip(tab.iterations_mean, tab.iterations_min, tab.iterations_max)],
    "Runs at 500-iteration limit": [f"{int(h)}/{int(n)}" for h, n in zip(tab.hit_maxiter, tab.runs)],
    "Run time, min (mean ± SD)": [f"{m:.1f} ± {s:.1f}" for m, s in zip(tab.minutes_mean, tab.minutes_sd)],
    "Time saved vs 1e-4": [f"{t:.0f}%" for t in tab["time_saved_%"]],
    "Δ held-out LL/bin vs 1e-4": [f"{x:+.4f}" for x in tab.delta_heldout_vs_ref],
})
print(paper.to_markdown(index=False))        # paste into your report (needs: pip install tabulate)