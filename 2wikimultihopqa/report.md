# 2WikiMultiHopQA Easiness Analysis Report

**Dataset:** LongBench `2wikimqa` subset (200 questions), enriched with original supporting_facts and evidences.
**Date:** 2026-03-18
**Embedding model:** all-MiniLM-L6-v2 (384-dim, CPU)

## Dataset Overview

| Statistic | Value |
|---|---|
| Total questions | 200 |
| Unique passages in corpus | 1,412 |
| Passages per question | 10 |
| Unique golden passages | 470 |
| Golden passages per question | ~2.4 |

**Question type distribution:**

| Type | Count |
|---|---|
| compositional | 91 |
| comparison | 46 |
| bridge_comparison | 37 |
| inference | 26 |

**Evidence chain lengths:** 162 questions have 2 evidence triples, 38 have 4 (bridge_comparison).

## FusionRAG Easiness Metrics

FusionRAG caches each chunk conditioned on its top-k semantically similar corpus chunks. It succeeds when the retriever's top-k naturally includes the actual golden companions.

| Metric | Value | Interpretation |
|---|---|---|
| **GTKR** (Golden-in-Top-K Rate) | **0.414** | 41% of golden chunks find their companion golden chunks in top-10 similar passages. **HIGH** — offline conditioning captures cross-attention for free. |
| **CTKO** (Context-in-Top-K Overlap) | **0.162** | 16% Jaccard overlap between top-k similar and actual context neighbors. **HIGH** for a corpus of 1,412. |
| **GSSC** (Golden Set Semantic Cohesion) | **0.388** | Moderate pairwise similarity between golden chunks. High enough that semantic retrieval reliably groups them. |

**Why FusionRAG succeeds here:** Golden chunks in 2WikiMultiHopQA are topically related (they share Wikipedia entities, and Wikipedia articles about related entities are semantically similar). A simple retriever easily finds the right companions during offline conditioning.

## LMCache Easiness Metrics

LMCache caches each chunk on first encounter and reuses the cached KV states. It succeeds when chunks are rarely reused or when reuse contexts are similar to first contexts.

| Metric | Value | Interpretation |
|---|---|---|
| **Chunk Reuse Rate** | **12.5%** (177/1,412) | Only 177 chunks appear more than once. **Caching is barely exercised.** |
| **Golden Chunk Reuse** | **4/470** (0.85%) | Only 4 golden chunks are reused across questions. The failure mode (wrong cached cross-attention) almost never triggers. |
| **Max golden chunk reuse** | **2** | No golden chunk appears more than twice. |
| **Context Stability** | **0.714** | When chunks ARE reused, context similarity is 0.71 — the single cached version is representative. |
| **Positional Consistency** | variance = 5.73 | Moderate positional variance, but irrelevant given near-zero golden reuse. |
| **FCGO** (First-Context Golden Overlap) | **0.0** (n=4) | Too few data points to be meaningful. |

**Why LMCache succeeds here:** The benchmark simply doesn't reuse chunks enough. With only 4 golden chunks reused (and only once each), the single-cache assumption is never meaningfully tested.

## Shared Metrics

| Metric | Value | Interpretation |
|---|---|---|
| **Information Concentration** | **0.349** | 35% of sentences in golden chunks are actually needed. Moderate — CacheBlend's layer-1 diff token selection has a reasonable signal. |

## Chunk Appearance Distribution

See `chunk_frequency_cdf.png` for figures.

- **87.5% of chunks appear exactly once** (1,235/1,412)
- The distribution has a very long tail: a few popular Wikipedia articles (e.g., common entities) appear up to 30 times
- **Golden chunks almost never repeat**: max 2 appearances, only 4 of 470 golden chunks are reused

## Verdict

**2WikiMultiHopQA is EASY for both FusionRAG and LMCache.** The benchmark does not stress cache reuse methods because:

1. **For FusionRAG:** Golden chunks are semantically close (GTKR=0.41), so offline conditioning with a retriever naturally captures the right cross-attention patterns.

2. **For LMCache:** Chunks are barely reused (12.5% overall, 0.85% golden), so the single-cache assumption is almost never tested. The failure mode — cached attention on wrong tokens due to different reuse context — essentially never triggers.

**MIRAGE addresses both weaknesses by design:**
- Golden chunks are linked by shared entities, NOT semantic similarity → low GSSC, low GTKR → breaks FusionRAG
- Every chunk is reused 12+ times in different contexts → high reuse, 100% recontextualization → breaks LMCache
- Information multiplexing ensures different queries activate different tokens in the same chunk → low information concentration → breaks CacheBlend's token selection
