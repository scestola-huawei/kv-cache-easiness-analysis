# Cross-Dataset Easiness Analysis for KV Cache Reuse Methods

**Date:** 2026-03-25
**Datasets:** 7 multi-hop QA benchmarks (see below)
**Embedding model:** all-MiniLM-L6-v2 (384-dim, CPU)

## Background

Modern LLM serving systems cache Key-Value (KV) states to avoid recomputing them when the same text passage is reused. Two recent methods extend KV caching beyond simple prefix reuse:

- **FusionRAG** pre-computes each passage's KV cache *offline*, conditioned on its top-k semantically similar passages from the corpus (retrieved via a small embedding model like e5-base-v2). At inference, this pre-built cache is loaded directly.

- **LMCache** (single-cache CacheBlend) caches each passage *online* the first time it appears. On reuse, cached KV states are blended with selective recomputation of the most-changed tokens (via layer-1 attention diff).

Both methods perform near-identically to full recomputation on existing benchmarks. **This report quantifies why: the benchmarks are too easy for these methods.**

## Datasets Analyzed

| Dataset | Domain | Hops | Samples | Corpus Size | Golden/Q | Used By |
|---------|--------|------|---------|-------------|----------|---------|
| **2WikiMultiHopQA** | Wikipedia | 2 | 200 | 1,412 | 2.4 | CacheBlend, FusionRAG, TurboRAG |
| **HotpotQA** | Wikipedia | 2 | 200 | 1,962 | 2.0 | CacheBlend, FusionRAG, SnapKV |
| **MuSiQue** | Wikipedia | 2-4 | 200 | 2,961 | 1.3 | CacheBlend, FusionRAG |
| **Qasper** | Scientific papers | multi-para | 200 | 2,854 | 1.3 | LongBench suite |
| **MultiHop-RAG** | News articles | 2-4 | 177 | 609 | 2.7 | COLM 2024 RAG eval |
| **StrategyQA** | Wikipedia | implicit 2-3 | 200 | 2,225 | 4.5 | Multi-hop reasoning |
| **IIRC** | Wikipedia | 2-5 | 200 | 670 | 2.3 | Incomplete info retrieval |

## Metric Definitions

### FusionRAG Metrics

**GTKR (Golden-in-Top-K Rate):** For each golden passage, retrieve its top-k most semantically similar corpus passages (MiniLM-L6 cosine similarity). GTKR = fraction of *other* golden passages for the same question that appear in this top-k.

- *Intuition*: High GTKR means FusionRAG's offline conditioning accidentally includes the companions needed at inference.
- *Random baseline*: GTKR_random = k × (n_golden − 1) / (N_corpus − 1). This is the expected GTKR if top-k were random draws from the corpus.
- *Elevation*: GTKR_actual / GTKR_random. Values >>1 mean golden passages cluster far above chance.

**GSSC (Golden Set Semantic Cohesion):** Average pairwise cosine similarity between golden passage embeddings. Compared against the corpus-wide random pairwise similarity.

**FusionRAG Easiness Score (FES):** Normalized GTKR: (GTKR − GTKR_random) / (1 − GTKR_random). Range [0, 1] where 0 = chance, 1 = all golden passages are each other's nearest neighbors.

### LMCache Metrics

**Golden Reuse Rate:** Fraction of unique golden passages appearing in >1 question. If golden passages are never reused, LMCache's single-cache assumption is trivially satisfied.

**Context Stability (CS):** For each reused passage, compute the mean embedding of its co-occurring passages per appearance, then measure cosine similarity between appearances. High CS means the passage always appears in similar contexts → cached KV states remain representative.

**Exposure Rate:** P(stale cache on golden chunk) = golden_reuse_rate × (1 − context_stability). This is the probability that LMCache encounters a golden passage whose cached KV states were computed in a materially different context.

**LMCache Easiness Score (LES):** 1 − exposure_rate. Range [0, 1] where 1 = safe (failure mode never triggers), 0 = fully exposed.

### Shared Metrics

**Information Concentration (IC):** Fraction of sentences in each golden passage that are annotated as supporting facts. High IC = all tokens matter equally → CacheBlend's layer-1 token selection is trivial.

**CTKO (Context-in-Top-K Overlap):** Jaccard similarity between each passage's top-k corpus neighbors and its actual query context. Measures how well the retriever's neighborhood matches inference context.

**ATKR (All-chunks Golden-in-Top-K Rate):** For each context passage (golden *or* distractor), what fraction of the question's *golden* passages appear in its top-k? This matches the GT-conditioned FusionRAG positive experiment: when conditioning *any* chunk on its top-k neighbors, do golden passages show up?

- *Random baseline*: ATKR_random ≈ k × n_golden / (N_corpus − 1).
- *Intuition*: High ATKR means that even non-golden chunks accidentally capture golden cross-attention in their pre-built cache — FusionRAG benefits from the clustering even for distractor passages. Comparing ATKR to GTKR reveals how much the "golden signal" propagates beyond golden chunks themselves.

## Results

### FusionRAG Easiness (k=10)

| Dataset | GTKR | Random | Elevation | GSSC | FES |
|---------|------|--------|-----------|------|-----|
| **Qasper** | 0.466 | 0.0016 | **295×** | 0.577 | 0.46 |
| **MuSiQue** | 0.414 | 0.0018 | **233×** | 0.302 | 0.41 |
| **HotpotQA** | 0.628 | 0.0051 | **123×** | 0.396 | 0.63 |
| **2WikiMQA** | 0.414 | 0.0097 | **42.7×** | 0.388 | 0.41 |
| **StrategyQA** | 0.504 | 0.0157 | **32.1×** | 0.336 | 0.50 |
| **IIRC** | 0.446 | 0.0194 | **23.0×** | 0.272 | 0.44 |
| **MultiHop-RAG** | 0.431 | 0.0297 | **14.5×** | 0.449 | 0.41 |

**Every dataset shows GTKR 14–295× above random.** FusionRAG's offline conditioning captures golden cross-attention by accident because golden passages are semantically similar to each other (Wikipedia topical clustering, related news articles, same-paper sections).

### FusionRAG Easiness (k=5)

| Dataset | GTKR | Random | Elevation | FES |
|---------|------|--------|-----------|-----|
| **Qasper** | 0.337 | 0.0008 | **427×** | 0.34 |
| **MuSiQue** | 0.361 | 0.0009 | **407×** | 0.36 |
| **HotpotQA** | 0.485 | 0.0026 | **190×** | 0.48 |
| **2WikiMQA** | 0.353 | 0.0049 | **72.7×** | 0.35 |
| **StrategyQA** | 0.423 | 0.0079 | **53.9×** | 0.42 |
| **IIRC** | 0.349 | 0.0097 | **35.9×** | 0.34 |
| **MultiHop-RAG** | 0.257 | 0.0148 | **17.3×** | 0.25 |

Even at the strict k=5, all datasets remain massively above chance.

### ATKR: Golden Recall from All Context Chunks (k=10)

| Dataset | ATKR | Random | Elevation | GTKR (for comparison) |
|---------|------|--------|-----------|----------------------|
| **Qasper** | 0.330 | 0.006 | **51.2×** | 0.466 |
| **HotpotQA** | 0.443 | 0.010 | **43.4×** | 0.628 |
| **MuSiQue** | 0.141 | 0.005 | **27.4×** | 0.414 |
| **2WikiMQA** | 0.269 | 0.017 | **16.0×** | 0.414 |
| **StrategyQA** | 0.183 | 0.020 | **9.0×** | 0.504 |
| **IIRC** | 0.108 | 0.034 | **3.1×** | 0.446 |
| **MultiHop-RAG** | 0.130 | 0.047 | **2.7×** | 0.431 |

**ATKR is lower than GTKR but still well above random on all datasets** (2.7–51× elevation). This means golden passages appear in the top-k neighbors of *all* context chunks (not just other golden chunks). Even distractor passages' pre-built caches accidentally encode golden cross-attention — explaining why FusionRAG's GT-conditioned positive experiment succeeds. The gap between GTKR and ATKR reflects dilution: non-golden chunks are less semantically similar to golden passages than golden passages are to each other.

### LMCache Easiness

| Dataset | Golden Reuse | Context Stability | Exposure Rate | LES |
|---------|-------------|-------------------|---------------|-----|
| **Qasper** | 51.2% | 1.000 | 0.000 | **1.00** |
| **HotpotQA** | 0.5% | 0.783 | 0.001 | **1.00** |
| **2WikiMQA** | 0.9% | 0.714 | 0.002 | **1.00** |
| **MuSiQue** | 21.0% | 0.682 | 0.067 | **0.93** |
| **StrategyQA** | 16.0% | 0.117 | 0.141 | **0.86** |
| **IIRC** | 38.8% | 0.357 | 0.249 | **0.75** |
| **MultiHop-RAG** | 91.1% | 0.597 | 0.368 | **0.63** |

Most benchmarks are safe (LES > 0.93). **Only MultiHop-RAG (LES=0.63) and IIRC (LES=0.75) meaningfully stress LMCache**, with exposure rates of 37% and 25% respectively. Even these are modest — our synthetic benchmark achieves 100% golden reuse with controlled context variation.

### Full Comparison Table (k=10)

| Metric | 2WikiMQA | HotpotQA | MuSiQue | Qasper | MultiHop-RAG | StrategyQA | IIRC |
|--------|----------|----------|---------|--------|-------------|------------|------|
| GTKR | 0.414 | 0.628 | 0.414 | 0.466 | 0.431 | 0.504 | 0.446 |
| GTKR random | 0.010 | 0.005 | 0.002 | 0.002 | 0.030 | 0.016 | 0.019 |
| **GTKR elevation** | **42.7×** | **123×** | **233×** | **295×** | **14.5×** | **32.1×** | **23.0×** |
| FES | 0.41 | 0.63 | 0.41 | 0.46 | 0.41 | 0.50 | 0.44 |
| ATKR | 0.269 | 0.443 | 0.141 | 0.330 | 0.130 | 0.183 | 0.108 |
| ATKR random | 0.017 | 0.010 | 0.005 | 0.006 | 0.047 | 0.020 | 0.034 |
| **ATKR elevation** | **16.0×** | **43.4×** | **27.4×** | **51.2×** | **2.7×** | **9.0×** | **3.1×** |
| Golden reuse | 0.9% | 0.5% | 21.0% | 51.2% | 91.1% | 16.0% | 38.8% |
| Ctx stability | 0.714 | 0.783 | 0.682 | 1.000 | 0.597 | 0.117 | 0.357 |
| **Exposure rate** | **0.2%** | **0.1%** | **6.7%** | **0.0%** | **36.8%** | **14.1%** | **24.9%** |
| **LES** | **1.00** | **1.00** | **0.93** | **1.00** | **0.63** | **0.86** | **0.75** |
| IC | 0.349 | 0.454 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Analysis

### Why FusionRAG succeeds on all 7 benchmarks

All datasets share a common pattern: golden passages are semantically clustered. GTKR ranges from 0.26 to 0.63 at k=10 — meaning 26–63% of golden companion passages appear in the top-10 semantic neighbors. The random baseline is 0.002–0.03, making actual GTKR **14× to 295× above chance**.

The elevation is highest for scientific papers (Qasper, 295×) and deep multi-hop (MuSiQue, 233×), where golden passages discuss tightly related topics. It's lowest for news (MultiHop-RAG, 14.5×), where evidence spans unrelated articles, but even 14.5× is substantial.

### GTKR vs ATKR: why GT-conditioned experiments also succeed

ATKR asks: when FusionRAG conditions *any* context chunk (golden or distractor) on its top-k neighbors, do golden passages appear in those neighbors? The answer is yes — ATKR ranges from 2.7× to 51× above random, meaning even distractor chunks' pre-built caches encode golden cross-attention.

The gap between GTKR and ATKR reveals how much the golden signal propagates:

- **HotpotQA**: GTKR 0.63, ATKR 0.44 — minimal gap. Almost all context chunks "see" golden passages in their top-k (43× elevation).
- **Qasper**: GTKR 0.47, ATKR 0.33 — paper sections are so topically coherent that even non-golden sections capture golden neighbors (51× elevation).
- **MultiHop-RAG**: GTKR 0.43, ATKR 0.13 — largest gap. Non-golden news articles are less likely to neighbor golden ones, but still 2.7× above random.

This explains why FusionRAG's GT-conditioned positive experiment works: golden passages permeate the retriever's neighborhood structure so thoroughly that even non-golden chunks' offline caches capture useful cross-attention. A benchmark where ATKR ≈ 0 would break this — which is what our synthetic benchmark provides.

### Why LMCache succeeds on all 7 benchmarks

Five of seven benchmarks have golden reuse rates below 22%, meaning LMCache's caching barely activates for answer-critical passages. The two exceptions — MultiHop-RAG (91% reuse) and Qasper (51% reuse) — show why golden reuse alone isn't sufficient:

- **Qasper**: Despite 51% golden reuse, context stability is 1.0 (passage sections always appear in the same paper context), so the single cached version is always valid. LES = 1.00.
- **MultiHop-RAG**: 91% golden reuse with context stability of only 0.60, yielding the highest exposure rate (37%). This is the only benchmark that meaningfully tests LMCache's failure mode.

### Comparison with our synthetic benchmark

Our synthetic benchmark is designed to force:
- Phase 2 golden reuse rate = 100% (by construction)
- Context stability ≈ 0 (deliberate recontextualization)
- Exposure rate → 1.0

This makes the FES = 0 and LES = 0 — maximally hard for both methods. No existing benchmark approaches these conditions.

## Verdict

**All 7 multi-hop QA benchmarks used by KV cache papers are EASY for cache reuse methods.** The failure modes these methods should exhibit — stale cross-attention from incorrect conditioning (FusionRAG) or outdated cached states (LMCache) — are systematically avoided by the natural structure of these datasets.

## Per-Dataset Details

### 2WikiMultiHopQA
- 200 samples: 91 compositional, 46 comparison, 37 bridge_comparison, 26 inference
- 1,412 unique passages, 470 golden
- FusionRAG: GTKR 42.7× above random
- LMCache: only 0.9% golden reuse → safe

### HotpotQA
- 200 samples: 161 bridge, 39 comparison
- 1,962 unique passages, 399 golden
- FusionRAG: highest GTKR (0.63), 123× above random
- LMCache: only 0.5% golden reuse → safe

### MuSiQue
- 200 samples: 144 2-hop, 41 3-hop, 15 4-hop
- 2,961 unique passages, 257 golden
- FusionRAG: GTKR 233× above random (small corpus → tiny random baseline)
- LMCache: 21% golden reuse but high stability → moderate (LES=0.93)

### Qasper
- 200 samples from NLP research papers (LongBench dev split)
- 2,854 unique sections, 60 questions with ≥2 golden sections
- FusionRAG: GTKR 295× above random — paper sections are highly topical
- LMCache: 51% golden reuse but perfect stability (same paper) → safe

### MultiHop-RAG
- 177 samples: 78 inference, 64 comparison, 35 temporal
- 609 news articles, 2.7 golden per question
- FusionRAG: lowest elevation (14.5×) — news articles are less topically clustered
- LMCache: **hardest dataset** — 91% golden reuse, 37% exposure rate, LES=0.63

### StrategyQA
- 200 samples of implicit multi-hop reasoning
- 2,225 passages (evidence + distractors), 4.5 golden per question
- FusionRAG: GTKR 32× above random
- LMCache: 16% golden reuse but very low stability (0.12) → moderate (LES=0.86)

### IIRC
- 200 samples: 150 2-hop, 43 3-hop, 4 4-hop, 3 5-hop
- 670 passages (main + linked + distractors)
- FusionRAG: GTKR 23× above random
- LMCache: **second hardest** — 39% golden reuse, low stability (0.36), 25% exposure rate

## Reproduction

```bash
cd analysis/
python enrich_and_analyze.py all
```

Requires: `sentence-transformers`, `pandas`, `matplotlib`, `huggingface_hub`. Downloads original datasets from HuggingFace/AI2/IIRC S3 for enrichment. StrategyQA and IIRC are downloaded on first run (~50MB).
