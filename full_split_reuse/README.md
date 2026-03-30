# Full-Split Reuse Analysis

This folder contains analysis of golden chunk reuse patterns in MuSiQue at
different evaluation scales, and an adversarially-constructed 200-sample subset
designed to maximally stress-test LMCache.

## Background

Standard KV cache reuse papers evaluate on 200-sample LongBench subsets.
At that scale, golden chunk reuse is nearly absent (exposure rate 0.14–0.19).
This folder shows what happens at full scale and provides a controlled hard subset.

## Files

| File | Description |
|---|---|
| `musique_adversarial_200.jsonl` | 200-question hard subset (see below) |
| `musique_hard_subset_500.jsonl` | 500-question hard subset (exposure ~0.85) |
| `make_figures.py` | Script to reproduce all figures |
| `fig1_metrics_comparison.png` | Bar chart: exposure rate, context distance, dist≥0.9 |
| `fig2_jaccard_distributions.png` | Histograms of context drift at cache hits |
| `fig3_hardness_spectrum.png` | 2D hardness spectrum (exposure × distance) |
| `fig4_reuse_distribution.png` | Golden chunk reuse count distributions |

## Hardness Spectrum (key result)

| Setting | Exposure Rate | Mean Jaccard Dist | dist≥0.9 | LES |
|---|---|---|---|---|
| Standard 200 (papers) | 0.19 | 0.79 | 33% | 0.86 |
| MuSiQue Full Dev (4,834 q) | 0.74 | 0.71 | 31% | 0.52 |
| Adversarial 200 (ours) | 0.60 | 0.88 | 60% | 0.66 |
| Synthetic Benchmark | ~0.91 | ~0.95 | ~78% | ~0.00 |

## How the Adversarial 200 Was Built

**Goal**: construct a 200-question subset from MuSiQue full dev that maximizes
both exposure rate (how often LMCache must serve a cached KV state) and context
distance (how different the current context is from the first-cache context).

**Algorithm**:

1. **Score each golden chunk** by adversarialness = `reuse_count × max_pairwise_jaccard_distance`.
   This selects chunks that (a) appear in many questions and (b) appear with
   maximally different companions each time.

2. **Select top-30 anchor chunks** by this score. Top anchors include
   "Geography of Myanmar" (67 questions, max dist 0.971), "Myanmar" (66, 0.973),
   "Geography of Saudi Arabia" (64, 0.974), etc.

3. **For each anchor**, select:
   - 1 first-encounter question (earliest occurrence — fills the cache)
   - Up to 4 re-encounter questions with highest Jaccard distance from first context
     (these are cache hits with maximally stale states)

4. **Order the subset**: first-encounter questions first, then re-encounters sorted
   by distance descending. This ensures the cache is populated before hits occur.

5. **Trim to 200** questions.

**Result**: exposure rate 0.60, mean context distance 0.88, 60% of hits have
distance ≥ 0.9 — the most adversarial 200-sample subset constructable from
MuSiQue without going to the full 4,834-question dev set.

**Why this doesn't replace the synthetic benchmark**: MuSiQue questions have
20 passages each, so even maximally adversarial subsets have zero-overlap rate = 0%
(some distractors always co-occur across questions). The synthetic benchmark
achieves ~78% zero-overlap because it uses 4-chunk contexts that change completely.
The synthetic benchmark tests a regime unreachable by MuSiQue subsampling.

## Data Source

MuSiQue full dev: `bdsaglam/musique` on HuggingFace (public mirror of
allenai/musique). File: `musique_full_v1.0_dev.jsonl` (4,834 questions).

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("bdsaglam/musique", "musique_full_v1.0_dev.jsonl", repo_type="dataset")
```
