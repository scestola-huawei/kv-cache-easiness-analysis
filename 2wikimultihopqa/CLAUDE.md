# 2WikiMultiHopQA Easiness Analysis

## Goal

Quantify why FusionRAG and LMCache (single-cache CacheBlend) perform near full-recompute on 2WikiMultiHopQA LongBench (200 samples). The claim: **these methods succeed here because the benchmark is too easy for them, not because the methods are robust.** We compute scalar metrics that measure "easiness" for each method, to contrast with MIRAGE where the same metrics predict failure.

## Dataset

- **Source:** LongBench `2wikimqa` subset (200 questions), enriched with original `supporting_facts` and `evidences` from `xanhho/2WikiMultihopQA` train split.
- **File:** `2wikimqa_longbench_enriched.jsonl`
- **Structure per sample:** `context` (flat text with "Passage N:" markers), `supporting_facts` ([title, sent_id] pairs), `evidences` (knowledge triples), `type` (compositional/comparison/bridge_comparison/inference).

## Embedding Model

`sentence-transformers/all-MiniLM-L6-v2` — runs on CPU, 384-dim embeddings. Used as a proxy for the small retriever model FusionRAG would use.

## Metrics

### A. FusionRAG Easiness (offline semantic conditioning)

FusionRAG caches each chunk conditioned on its top-k semantically similar corpus chunks. It works well when the retriever's top-k naturally includes the actual golden companions.

1. **Golden-in-Top-K Rate (GTKR):** For each golden chunk in a question, retrieve its top-k most similar chunks from the full corpus. What fraction of the OTHER golden chunks for this question appear in top-k? High GTKR → offline conditioning already captures the needed cross-attention.

2. **Context-in-Top-K Overlap (CTKO):** For each chunk in a query's context, Jaccard overlap between its top-k similar corpus chunks and the actual context neighbors. High overlap → offline conditioning ≈ actual inference context.

3. **Golden Set Semantic Cohesion (GSSC):** Average pairwise cosine similarity between golden chunks for each question. High cohesion → retriever naturally groups golden chunks together → FusionRAG benefits. (MIRAGE forces low cohesion by linking chunks via shared entity, not topic.)

### B. LMCache Easiness (single cached version per chunk)

LMCache caches each chunk the first time it appears. On reuse, the cached KV states (computed in the first context) are reused with blending. It works well when the first context is representative of later contexts.

4. **Chunk Reuse Factor:** How many passages are reused across the 200 queries? If near-zero, caching is barely exercised. Distribution of reuse counts.

5. **First-Context Golden Overlap (FCGO):** When a chunk is reused, what fraction of the golden chunks in the NEW query were also present in the FIRST query's context? High overlap → cached cross-attention with the right companions is already in the KV states.

6. **Context Stability (CS):** For each reused chunk, cosine similarity between the mean embedding of the first-appearance context and each subsequent reuse context. High stability → single cached version is representative.

7. **Positional Consistency (PC):** For each reused chunk, variance of its position (index among context passages) across appearances. Low variance → less RoPE mismatch on reuse.

### C. Shared / Cross-Cutting

8. **Information Concentration (IC):** For each golden chunk, what fraction of its sentences are in `supporting_facts`? High concentration → even approximate token selection (layer-1 diff) finds the right tokens. Low concentration (multiplexing) → CacheBlend's selection misses critical tokens.

9. **Hop Distribution:** Breakdown by question type and evidence chain length. Single-hop or simple comparisons are inherently easier for any reuse method.

## Pipeline

1. Parse the enriched JSONL → extract structured passages from flat context
2. Download `all-MiniLM-L6-v2`, embed all unique passages
3. For each question, identify golden passages via `supporting_facts` titles
4. Compute all 9 metrics
5. Output: pretty-printed report + JSON stats + per-question CSV for further analysis

## Output Files

- `easiness_report.txt` — human-readable summary with all metrics
- `easiness_stats.json` — machine-readable metrics
- `per_question_metrics.csv` — per-question breakdown for plotting

## Expected Result

High GTKR, high GSSC, low reuse, high context stability → the benchmark is easy for both methods. MIRAGE's same metrics should show the opposite, justifying the need for a harder benchmark.
