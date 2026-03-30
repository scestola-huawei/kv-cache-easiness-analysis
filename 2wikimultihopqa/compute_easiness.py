"""
Compute easiness metrics for FusionRAG and LMCache on 2WikiMultiHopQA LongBench subset.
See CLAUDE.md in this folder for metric definitions.
"""

import json
import csv
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── Load data ──────────────────────────────────────────────────────────

DATA_PATH = Path(__file__).parent / "2wikimqa_longbench_enriched.jsonl"


def load_data():
    samples = []
    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            # Parse structured context from JSON string
            if isinstance(s["context_structured"], str):
                s["context_structured"] = json.loads(s["context_structured"])
            # Parse supporting_facts if string
            if isinstance(s["supporting_facts"], str):
                s["supporting_facts"] = json.loads(s["supporting_facts"])
            if isinstance(s["evidences"], str):
                s["evidences"] = json.loads(s["evidences"])
            samples.append(s)
    return samples


def extract_passages(samples):
    """Extract all unique passages as {title: full_text} and per-question passage lists."""
    corpus = {}  # title -> full text
    per_question = []  # list of [{title, text, is_golden, golden_sent_ids}]

    for s in samples:
        ctx = s["context_structured"]
        sf_titles = {sf[0] for sf in s["supporting_facts"]}
        sf_by_title = defaultdict(list)
        for title, sent_id in s["supporting_facts"]:
            sf_by_title[title].append(sent_id)

        q_passages = []
        for title, sentences in ctx:
            text = " ".join(sentences)
            corpus[title] = text
            q_passages.append({
                "title": title,
                "text": text,
                "sentences": sentences,
                "is_golden": title in sf_titles,
                "golden_sent_ids": sf_by_title.get(title, []),
            })
        per_question.append(q_passages)

    return corpus, per_question


# ── Embedding ──────────────────────────────────────────────────────────


def compute_embeddings(corpus):
    """Embed all passages using sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    titles = sorted(corpus.keys())
    texts = [corpus[t] for t in titles]

    print(f"Embedding {len(texts)} unique passages...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    title_to_idx = {t: i for i, t in enumerate(titles)}
    return titles, embeddings, title_to_idx


# ── FusionRAG Metrics ──────────────────────────────────────────────────


def compute_fusionrag_metrics(samples, per_question, titles, embeddings, title_to_idx, top_k=10):
    """Compute GTKR, CTKO, GSSC."""
    # Precompute similarity matrix
    print("Computing similarity matrix...")
    sim_matrix = embeddings @ embeddings.T  # (N, N)

    gtkr_scores = []
    ctko_scores = []
    gssc_scores = []

    for i, (s, passages) in enumerate(zip(samples, per_question)):
        golden_titles = [p["title"] for p in passages if p["is_golden"]]
        context_titles = [p["title"] for p in passages]

        # ── GTKR: for each golden chunk, are other golden chunks in its top-k? ──
        if len(golden_titles) >= 2:
            for gt in golden_titles:
                if gt not in title_to_idx:
                    continue
                idx = title_to_idx[gt]
                sims = sim_matrix[idx]
                # Top-k excluding self
                top_indices = np.argsort(sims)[::-1]
                top_titles_k = []
                for ti in top_indices:
                    if titles[ti] != gt:
                        top_titles_k.append(titles[ti])
                    if len(top_titles_k) >= top_k:
                        break
                other_golden = set(golden_titles) - {gt}
                if other_golden:
                    found = len(other_golden & set(top_titles_k))
                    gtkr_scores.append(found / len(other_golden))

        # ── CTKO: for each context chunk, Jaccard of top-k with actual context ──
        for ct in context_titles:
            if ct not in title_to_idx:
                continue
            idx = title_to_idx[ct]
            sims = sim_matrix[idx]
            top_indices = np.argsort(sims)[::-1]
            top_titles_k = []
            for ti in top_indices:
                if titles[ti] != ct:
                    top_titles_k.append(titles[ti])
                if len(top_titles_k) >= top_k:
                    break
            context_neighbors = set(context_titles) - {ct}
            top_set = set(top_titles_k)
            if context_neighbors:
                jaccard = len(context_neighbors & top_set) / len(context_neighbors | top_set)
                ctko_scores.append(jaccard)

        # ── GSSC: pairwise cosine similarity between golden chunks ──
        if len(golden_titles) >= 2:
            golden_idxs = [title_to_idx[t] for t in golden_titles if t in title_to_idx]
            if len(golden_idxs) >= 2:
                golden_embs = embeddings[golden_idxs]
                pairwise = golden_embs @ golden_embs.T
                # Upper triangle, excluding diagonal
                n = len(golden_idxs)
                pair_sims = [pairwise[a, b] for a in range(n) for b in range(a + 1, n)]
                gssc_scores.append(np.mean(pair_sims))

    return {
        "GTKR": {
            "mean": float(np.mean(gtkr_scores)) if gtkr_scores else 0,
            "median": float(np.median(gtkr_scores)) if gtkr_scores else 0,
            "std": float(np.std(gtkr_scores)) if gtkr_scores else 0,
            "n": len(gtkr_scores),
        },
        "CTKO": {
            "mean": float(np.mean(ctko_scores)) if ctko_scores else 0,
            "median": float(np.median(ctko_scores)) if ctko_scores else 0,
            "std": float(np.std(ctko_scores)) if ctko_scores else 0,
            "n": len(ctko_scores),
        },
        "GSSC": {
            "mean": float(np.mean(gssc_scores)) if gssc_scores else 0,
            "median": float(np.median(gssc_scores)) if gssc_scores else 0,
            "std": float(np.std(gssc_scores)) if gssc_scores else 0,
            "n": len(gssc_scores),
        },
    }


# ── LMCache Metrics ───────────────────────────────────────────────────


def compute_lmcache_metrics(samples, per_question, titles, embeddings, title_to_idx):
    """Compute reuse factor, FCGO, context stability, positional consistency."""

    # Track chunk appearances in order (simulating sequential processing)
    chunk_appearances = defaultdict(list)  # title -> [(query_idx, position, context_titles)]
    for qi, passages in enumerate(per_question):
        context_titles = [p["title"] for p in passages]
        for pos, p in enumerate(passages):
            chunk_appearances[p["title"]].append({
                "query_idx": qi,
                "position": pos,
                "context_titles": context_titles,
            })

    # ── Reuse Factor ──
    reuse_counts = {t: len(apps) for t, apps in chunk_appearances.items()}
    reused_chunks = {t: apps for t, apps in chunk_appearances.items() if len(apps) > 1}

    reuse_dist = defaultdict(int)
    for c in reuse_counts.values():
        reuse_dist[c] += 1

    # ── FCGO: first-context golden overlap ──
    fcgo_scores = []
    for qi, (s, passages) in enumerate(zip(samples, per_question)):
        golden_titles = {p["title"] for p in passages if p["is_golden"]}
        context_titles = set(p["title"] for p in passages)

        for gt in golden_titles:
            apps = chunk_appearances[gt]
            if len(apps) < 2:
                continue
            # Find first appearance
            first_app = min(apps, key=lambda a: a["query_idx"])
            if first_app["query_idx"] == qi:
                continue  # This IS the first appearance
            # What golden chunks in THIS query were also in the first context?
            first_context = set(first_app["context_titles"])
            other_golden = golden_titles - {gt}
            if other_golden:
                overlap = len(other_golden & first_context) / len(other_golden)
                fcgo_scores.append(overlap)

    # ── Context Stability ──
    cs_scores = []
    for title, apps in reused_chunks.items():
        if title not in title_to_idx:
            continue
        # Compute mean embedding of each appearance's context
        context_embs = []
        for app in apps:
            ctx_idxs = [title_to_idx[t] for t in app["context_titles"] if t in title_to_idx and t != title]
            if ctx_idxs:
                mean_emb = embeddings[ctx_idxs].mean(axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                context_embs.append(mean_emb)

        if len(context_embs) >= 2:
            first_emb = context_embs[0]
            for later_emb in context_embs[1:]:
                cs_scores.append(float(first_emb @ later_emb))

    # ── Positional Consistency ──
    pc_variances = []
    for title, apps in reused_chunks.items():
        positions = [a["position"] for a in apps]
        if len(positions) >= 2:
            pc_variances.append(float(np.var(positions)))

    return {
        "reuse_factor": {
            "total_unique_chunks": len(chunk_appearances),
            "chunks_reused": len(reused_chunks),
            "reuse_rate": len(reused_chunks) / len(chunk_appearances) if chunk_appearances else 0,
            "max_reuse": max(reuse_counts.values()) if reuse_counts else 0,
            "mean_reuse": float(np.mean(list(reuse_counts.values()))) if reuse_counts else 0,
            "distribution": dict(sorted(reuse_dist.items())),
        },
        "FCGO": {
            "mean": float(np.mean(fcgo_scores)) if fcgo_scores else None,
            "median": float(np.median(fcgo_scores)) if fcgo_scores else None,
            "std": float(np.std(fcgo_scores)) if fcgo_scores else None,
            "n": len(fcgo_scores),
        },
        "context_stability": {
            "mean": float(np.mean(cs_scores)) if cs_scores else None,
            "median": float(np.median(cs_scores)) if cs_scores else None,
            "std": float(np.std(cs_scores)) if cs_scores else None,
            "n": len(cs_scores),
        },
        "positional_consistency": {
            "mean_variance": float(np.mean(pc_variances)) if pc_variances else None,
            "median_variance": float(np.median(pc_variances)) if pc_variances else None,
            "n": len(pc_variances),
        },
    }


# ── Shared Metrics ─────────────────────────────────────────────────────


def compute_shared_metrics(samples, per_question):
    """Compute information concentration and hop distribution."""

    # ── Information Concentration ──
    ic_scores = []
    for s, passages in zip(samples, per_question):
        for p in passages:
            if p["is_golden"] and p["sentences"]:
                n_golden_sents = len(p["golden_sent_ids"])
                n_total_sents = len(p["sentences"])
                if n_total_sents > 0:
                    ic_scores.append(n_golden_sents / n_total_sents)

    # ── Type / hop distribution ──
    type_dist = defaultdict(int)
    for s in samples:
        type_dist[s["type"]] += 1

    # Evidence chain length as proxy for hops
    hop_dist = defaultdict(int)
    for s in samples:
        n_evidences = len(s["evidences"])
        hop_dist[n_evidences] += 1

    return {
        "information_concentration": {
            "mean": float(np.mean(ic_scores)) if ic_scores else 0,
            "median": float(np.median(ic_scores)) if ic_scores else 0,
            "std": float(np.std(ic_scores)) if ic_scores else 0,
            "n": len(ic_scores),
        },
        "type_distribution": dict(sorted(type_dist.items())),
        "evidence_chain_length_distribution": dict(sorted(hop_dist.items())),
    }


# ── Per-question CSV ──────────────────────────────────────────────────


def compute_per_question_csv(samples, per_question, titles, embeddings, title_to_idx, sim_matrix, top_k=10):
    """Compute per-question metrics for CSV export."""
    rows = []
    chunk_appearances = defaultdict(list)
    for qi, passages in enumerate(per_question):
        for pos, p in enumerate(passages):
            chunk_appearances[p["title"]].append(qi)

    for qi, (s, passages) in enumerate(zip(samples, per_question)):
        golden_titles = [p["title"] for p in passages if p["is_golden"]]
        context_titles = [p["title"] for p in passages]

        # GTKR for this question
        gtkr_vals = []
        if len(golden_titles) >= 2:
            for gt in golden_titles:
                if gt not in title_to_idx:
                    continue
                idx = title_to_idx[gt]
                sims = sim_matrix[idx]
                top_indices = np.argsort(sims)[::-1]
                top_titles_k = []
                for ti in top_indices:
                    if titles[ti] != gt:
                        top_titles_k.append(titles[ti])
                    if len(top_titles_k) >= top_k:
                        break
                other_golden = set(golden_titles) - {gt}
                if other_golden:
                    found = len(other_golden & set(top_titles_k))
                    gtkr_vals.append(found / len(other_golden))

        # GSSC for this question
        gssc = None
        if len(golden_titles) >= 2:
            golden_idxs = [title_to_idx[t] for t in golden_titles if t in title_to_idx]
            if len(golden_idxs) >= 2:
                golden_embs = embeddings[golden_idxs]
                pw = golden_embs @ golden_embs.T
                n = len(golden_idxs)
                pair_sims = [pw[a, b] for a in range(n) for b in range(a + 1, n)]
                gssc = float(np.mean(pair_sims))

        # IC for this question
        ic_vals = []
        for p in passages:
            if p["is_golden"] and p["sentences"]:
                ic_vals.append(len(p["golden_sent_ids"]) / len(p["sentences"]) if p["sentences"] else 0)

        # Reuse info for golden chunks
        golden_reuse = [len(chunk_appearances[t]) for t in golden_titles]

        rows.append({
            "question_idx": qi,
            "question": s["input"][:100],
            "type": s["type"],
            "n_golden": len(golden_titles),
            "n_context": len(context_titles),
            "n_evidences": len(s["evidences"]),
            "gtkr": float(np.mean(gtkr_vals)) if gtkr_vals else None,
            "gssc": gssc,
            "info_concentration": float(np.mean(ic_vals)) if ic_vals else None,
            "golden_max_reuse": max(golden_reuse) if golden_reuse else 0,
            "golden_mean_reuse": float(np.mean(golden_reuse)) if golden_reuse else 0,
        })

    return rows


# ── Main ───────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("  2WikiMultiHopQA Easiness Analysis for FusionRAG & LMCache")
    print("=" * 60)

    print("\nLoading data...")
    samples = load_data()
    print(f"Loaded {len(samples)} samples")

    corpus, per_question = extract_passages(samples)
    print(f"Unique passages in corpus: {len(corpus)}")

    titles, embeddings, title_to_idx = compute_embeddings(corpus)

    print("\n" + "=" * 60)
    print("  FUSIONRAG EASINESS METRICS")
    print("=" * 60)
    fr_metrics = compute_fusionrag_metrics(samples, per_question, titles, embeddings, title_to_idx, top_k=10)
    for name, vals in fr_metrics.items():
        print(f"\n  {name}:")
        for k, v in vals.items():
            print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    print("\n" + "=" * 60)
    print("  LMCACHE EASINESS METRICS")
    print("=" * 60)
    lm_metrics = compute_lmcache_metrics(samples, per_question, titles, embeddings, title_to_idx)
    for name, vals in lm_metrics.items():
        print(f"\n  {name}:")
        if isinstance(vals, dict):
            for k, v in vals.items():
                if isinstance(v, float):
                    print(f"    {k}: {v:.4f}")
                else:
                    print(f"    {k}: {v}")

    print("\n" + "=" * 60)
    print("  SHARED METRICS")
    print("=" * 60)
    shared = compute_shared_metrics(samples, per_question)
    for name, vals in shared.items():
        print(f"\n  {name}:")
        if isinstance(vals, dict):
            for k, v in vals.items():
                if isinstance(v, float):
                    print(f"    {k}: {v:.4f}")
                else:
                    print(f"    {k}: {v}")

    # ── Save JSON stats ──
    all_stats = {"fusionrag": fr_metrics, "lmcache": lm_metrics, "shared": shared}
    out_dir = Path(__file__).parent
    with open(out_dir / "easiness_stats.json", "w") as f:
        json.dump(all_stats, f, indent=2, default=str)
    print(f"\nStats saved to easiness_stats.json")

    # ── Save per-question CSV ──
    print("\nComputing per-question metrics...")
    sim_matrix = embeddings @ embeddings.T
    rows = compute_per_question_csv(samples, per_question, titles, embeddings, title_to_idx, sim_matrix)
    with open(out_dir / "per_question_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Per-question CSV saved to per_question_metrics.csv")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  SUMMARY — IS 2WikiMultiHopQA EASY?")
    print("=" * 60)
    gtkr = fr_metrics["GTKR"]["mean"]
    gssc = fr_metrics["GSSC"]["mean"]
    ctko = fr_metrics["CTKO"]["mean"]
    reuse_rate = lm_metrics["reuse_factor"]["reuse_rate"]
    reuse_n = lm_metrics["reuse_factor"]["chunks_reused"]
    total_chunks = lm_metrics["reuse_factor"]["total_unique_chunks"]
    fcgo = lm_metrics["FCGO"]["mean"]
    cs = lm_metrics["context_stability"]["mean"]
    ic = shared["information_concentration"]["mean"]

    print(f"""
  FusionRAG:
    GTKR  = {gtkr:.3f}  (golden chunks in top-k of each other? {'HIGH' if gtkr > 0.3 else 'LOW'})
    CTKO  = {ctko:.3f}  (context neighbors in top-k? {'HIGH' if ctko > 0.1 else 'LOW'})
    GSSC  = {gssc:.3f}  (golden chunks semantically similar? {'HIGH' if gssc > 0.5 else 'LOW'})

  LMCache:
    Reuse = {reuse_n}/{total_chunks} chunks ({reuse_rate:.1%})  ({'LOW — caching barely tested' if reuse_rate < 0.1 else 'MODERATE' if reuse_rate < 0.3 else 'HIGH'})
    FCGO  = {fcgo if fcgo is not None else 'N/A'}  (first-context has right golden companions?)
    CS    = {f'{cs:.3f}' if cs is not None else 'N/A'}  (context stability across reuses?)

  Shared:
    IC    = {ic:.3f}  (info concentration — fraction of chunk that's golden)

  Verdict: {'EASY — benchmark does not stress cache reuse methods' if gtkr > 0.2 or reuse_rate < 0.1 else 'MODERATE' if gtkr > 0.1 else 'HARD'}
""")


if __name__ == "__main__":
    main()
