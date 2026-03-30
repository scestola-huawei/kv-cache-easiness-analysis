import json
from collections import defaultdict
from pathlib import Path
import statistics
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HF_CACHE = Path(r"C:\Users\samue\.cache\huggingface\hub\datasets--bdsaglam--musique\snapshots\22873a405dd809893b22ada0b499299fb612d2df")
OUT = Path(r"C:\Users\samue\projects\kv_cache_benchmark\analysis\full_split_reuse")

# Load full dev
questions = []
with open(HF_CACHE / "musique_full_v1.0_dev.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        passages = [p.get("title","") for p in d.get("paragraphs",[])]
        golden = set(p.get("title","") for p in d.get("paragraphs",[]) if p.get("is_supporting", False))
        questions.append({"data": d, "passages": passages, "golden": golden, "ctx": frozenset(passages)})

def jaccard_dist(a, b):
    return 1 - len(a & b) / max(len(a | b), 1)

def compute_hit_distances_raw(data_list):
    first_ctx = {}
    hits, total = 0, 0
    dists = []
    for d in data_list:
        passages = [p.get("title","") for p in d.get("paragraphs",[])]
        golden = set(p.get("title","") for p in d.get("paragraphs",[]) if p.get("is_supporting", False))
        ctx = frozenset(passages)
        for t in golden:
            total += 1
            if t in first_ctx:
                hits += 1
                dists.append(jaccard_dist(first_ctx[t], ctx))
            else:
                first_ctx[t] = ctx
    return dists, hits / max(total, 1)

# Standard 200
std_dists, std_exp = compute_hit_distances_raw([q["data"] for q in questions[:200]])

# Adversarial 200
adv_data = []
with open(OUT / "musique_adversarial_200.jsonl", encoding="utf-8") as f:
    for line in f:
        adv_data.append(json.loads(line))
adv_dists, adv_exp = compute_hit_distances_raw(adv_data)

# Full dev (sample for distribution)
full_dists, full_exp = compute_hit_distances_raw([q["data"] for q in questions])

# Synthetic benchmark (reconstructed from report)
rng = np.random.RandomState(42)
syn_dists = list(np.concatenate([np.ones(78), rng.uniform(0.6, 0.95, 22)]))
syn_exp = 0.908

print(f"Standard 200:    exposure={std_exp:.3f}, mean_dist={statistics.mean(std_dists) if std_dists else 0:.3f}, n_hits={len(std_dists)}")
print(f"Adversarial 200: exposure={adv_exp:.3f}, mean_dist={statistics.mean(adv_dists) if adv_dists else 0:.3f}, n_hits={len(adv_dists)}")
print(f"Full dev:        exposure={full_exp:.3f}, mean_dist={statistics.mean(full_dists) if full_dists else 0:.3f}, n_hits={len(full_dists)}")
print(f"Synthetic:       exposure={syn_exp:.3f}, mean_dist={statistics.mean(syn_dists):.3f}")

def frac_above(dists, threshold):
    if not dists:
        return 0
    return sum(1 for x in dists if x >= threshold) / len(dists)

def mean_or_zero(dists):
    return statistics.mean(dists) if dists else 0.0

# ══════════════════════════════════════════════════════════════
# FIGURE 1: Bar chart — 3 key metrics across 4 settings
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
fig.suptitle("LMCache Cache Difficulty Across Evaluation Settings", fontsize=13, fontweight="bold")

labels = ["Standard 200\n(papers)", "MuSiQue\nFull Dev", "Adversarial\n200", "Synthetic\nBenchmark"]
colors = ["#4CAF50", "#8BC34A", "#FF9800", "#F44336"]

# Panel 1: Exposure rate
vals = [std_exp, full_exp, adv_exp, syn_exp]
bars = axes[0].bar(labels, vals, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
axes[0].set_ylim(0, 1.15)
axes[0].set_title("Exposure Rate", fontsize=11, fontweight="bold")
axes[0].set_ylabel("P(stale cache on golden chunk)")
for i, v in enumerate(vals):
    axes[0].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold", color=colors[i])
axes[0].axhline(1.0, color="gray", linestyle="--", alpha=0.4, linewidth=1)

# Panel 2: Mean context distance
vals2 = [mean_or_zero(std_dists), mean_or_zero(full_dists), mean_or_zero(adv_dists), mean_or_zero(syn_dists)]
axes[1].bar(labels, vals2, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
axes[1].set_ylim(0, 1.1)
axes[1].set_title("Mean Context Distance at Hit", fontsize=11, fontweight="bold")
axes[1].set_ylabel("Jaccard distance (0=same, 1=different)")
for i, v in enumerate(vals2):
    axes[1].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold", color=colors[i])

# Panel 3: Fraction of hits with dist >= 0.9
vals3 = [frac_above(std_dists, 0.9), frac_above(full_dists, 0.9),
         frac_above(adv_dists, 0.9), frac_above(syn_dists, 0.9)]
axes[2].bar(labels, vals3, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
axes[2].set_ylim(0, 1.1)
axes[2].set_title("Fraction of Hits with\nContext Distance >= 0.9", fontsize=11, fontweight="bold")
axes[2].set_ylabel("Fraction of cache hits")
for i, v in enumerate(vals3):
    axes[2].text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=11, fontweight="bold", color=colors[i])

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(OUT / "fig1_metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig1_metrics_comparison.png")

# ══════════════════════════════════════════════════════════════
# FIGURE 2: Jaccard distance distributions (histograms)
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=False)
fig.suptitle("Distribution of Context Drift at Cache Hits\n(Higher distance = more stale = more LMCache errors)",
             fontsize=12, fontweight="bold")

datasets = [
    (std_dists,  "Standard 200\n(papers)",      "#4CAF50", std_exp),
    (full_dists, "MuSiQue Full Dev\n(4,834 q)", "#8BC34A", full_exp),
    (adv_dists,  "Adversarial 200",             "#FF9800", adv_exp),
    (syn_dists,  "Synthetic Benchmark",          "#F44336", syn_exp),
]

bins = np.linspace(0, 1, 16)
for ax, (dists, label, color, exp) in zip(axes, datasets):
    if dists:
        ax.hist(dists, bins=bins, color=color, edgecolor="white", linewidth=0.5, density=True)
        m = statistics.mean(dists)
        ax.axvline(m, color="black", linestyle="--", linewidth=1.5, label=f"mean={m:.2f}")
        ax.legend(fontsize=9)
    ax.set_title(f"{label}\n(exposure={exp:.2f})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Jaccard distance")
    if ax == axes[0]:
        ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Shade the "very different" zone
    ax.axvspan(0.9, 1.0, alpha=0.15, color="red")
    if ax == axes[3]:
        ax.text(0.91, ax.get_ylim()[1]*0.8 if len(dists) > 0 else 1, "very\ndiff.", fontsize=8, color="red")

plt.tight_layout()
plt.savefig(OUT / "fig2_jaccard_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig2_jaccard_distributions.png")

# ══════════════════════════════════════════════════════════════
# FIGURE 3: 2D hardness spectrum scatter
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 6))

settings = [
    ("Standard MuSiQue 200\n(how papers evaluate)", std_exp,  mean_or_zero(std_dists),  "#4CAF50", 180),
    ("MuSiQue Full Dev\n(4,834 questions)",         full_exp, mean_or_zero(full_dists), "#8BC34A", 280),
    ("Adversarial\nMuSiQue 200",                   adv_exp,  mean_or_zero(adv_dists),  "#FF9800", 180),
    ("Synthetic\nBenchmark",                        syn_exp,  mean_or_zero(syn_dists),  "#F44336", 180),
]

# Shade regions
ax.axvspan(0, 0.35, alpha=0.06, color="green", label="_nolegend_")
ax.axvspan(0.35, 0.70, alpha=0.06, color="orange", label="_nolegend_")
ax.axvspan(0.70, 1.15, alpha=0.06, color="red", label="_nolegend_")
ax.text(0.17, 0.96, "EASY\n(current papers)", color="green", fontsize=9, alpha=0.8, ha="center", va="top")
ax.text(0.52, 0.96, "MEDIUM", color="darkorange", fontsize=9, alpha=0.8, ha="center", va="top")
ax.text(0.90, 0.96, "HARD", color="red", fontsize=9, alpha=0.8, ha="center", va="top")

offsets = [(-0.06, -0.06), (0.02, 0.02), (-0.06, 0.03), (0.02, -0.06)]
for (label, exp, dist, color, size), (ox, oy) in zip(settings, offsets):
    ax.scatter(exp, dist, s=size*2, color=color, edgecolors="black", linewidth=1.5, zorder=5)
    ax.annotate(label, (exp, dist),
                xytext=(exp + ox, dist + oy),
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.25, edgecolor=color),
                arrowprops=dict(arrowstyle="-", color=color, lw=1))

# Draw arrow progression
pts = [(s[1], s[2]) for s in settings]
for i in range(len(pts)-1):
    ax.annotate("", xy=(pts[i+1][0]-0.01, pts[i+1][1]),
                xytext=(pts[i][0]+0.01, pts[i][1]),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.8, connectionstyle="arc3,rad=0.1"))

ax.set_xlabel("Exposure Rate  (P(stale KV cache serves golden chunk))", fontsize=11)
ax.set_ylabel("Mean Context Distance at Cache Hit\n(Jaccard: 0=same companions, 1=completely different)", fontsize=11)
ax.set_title("Hardness Spectrum for LMCache Evaluation", fontsize=13, fontweight="bold")
ax.set_xlim(-0.05, 1.15)
ax.set_ylim(0.55, 1.0)
ax.grid(True, alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(OUT / "fig3_hardness_spectrum.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig3_hardness_spectrum.png")

# ══════════════════════════════════════════════════════════════
# FIGURE 4: Reuse count distribution — MuSiQue full vs 200
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
fig.suptitle("Golden Chunk Reuse Count Distribution", fontsize=12, fontweight="bold")

chunk_to_qidx_full = defaultdict(int)
for q in questions:
    for t in q["golden"]:
        if t: chunk_to_qidx_full[t] += 1

chunk_to_qidx_200 = defaultdict(int)
for q in questions[:200]:
    for t in q["golden"]:
        if t: chunk_to_qidx_200[t] += 1

for ax, counts_dict, label, color in [
    (axes[0], chunk_to_qidx_200,  "Standard 200 (papers)", "#4CAF50"),
    (axes[1], chunk_to_qidx_full, "Full Dev (4,834 q)",     "#8BC34A"),
]:
    counts = list(counts_dict.values())
    buckets = {"1": 0, "2": 0, "3-5": 0, "6-10": 0, ">10": 0}
    for c in counts:
        if c == 1: buckets["1"] += 1
        elif c == 2: buckets["2"] += 1
        elif c <= 5: buckets["3-5"] += 1
        elif c <= 10: buckets["6-10"] += 1
        else: buckets[">10"] += 1
    total = sum(buckets.values())
    keys = list(buckets.keys())
    pcts = [100*v/total for v in buckets.values()]
    bars = ax.bar(keys, pcts, color=color, edgecolor="black", linewidth=0.8)
    ax.set_title(f"{label}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Times chunk appears as golden")
    ax.set_ylabel("% of unique golden chunks")
    ax.set_ylim(0, max(pcts)*1.25)
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{pct:.0f}%", ha="center", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    reused_pct = 100 * sum(1 for c in counts if c > 1) / len(counts)
    ax.text(0.98, 0.95, f"Reused: {reused_pct:.0f}%", transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", edgecolor=color))

plt.tight_layout()
plt.savefig(OUT / "fig4_reuse_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved fig4_reuse_distribution.png")

print("\nAll 4 figures saved.")
