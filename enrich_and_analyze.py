"""
Generalized easiness analysis for multi-hop QA datasets.
Enriches samples with golden chunk metadata from original datasets,
then computes FusionRAG and LMCache easiness metrics with random baselines.

Usage:
  python enrich_and_analyze.py [dataset_name]
  # dataset_name: 2wikimqa, hotpotqa, musique, qasper, multihoprag,
  #               strategyqa, iirc, all
"""

import json
import csv
import sys
import re
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

ANALYSIS_DIR = Path(__file__).parent


# ══════════════════════════════════════════════════════════════════════
#  Dataset-specific enrichment
# ══════════════════════════════════════════════════════════════════════


def enrich_2wikimqa():
    """Already enriched — just load."""
    path = ANALYSIS_DIR / "2wikimultihopqa" / "2wikimqa_longbench_enriched.jsonl"
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if isinstance(s["context_structured"], str):
                s["context_structured"] = json.loads(s["context_structured"])
            if isinstance(s["supporting_facts"], str):
                s["supporting_facts"] = json.loads(s["supporting_facts"])
            samples.append(s)

    # Normalize to common format
    result = []
    for s in samples:
        sf_titles = {sf[0] for sf in s["supporting_facts"]}
        sf_by_title = defaultdict(list)
        for title, sid in s["supporting_facts"]:
            sf_by_title[title].append(sid)

        passages = []
        for title, sents in s["context_structured"]:
            passages.append({
                "title": title,
                "text": " ".join(sents),
                "sentences": sents,
                "is_golden": title in sf_titles,
                "golden_sent_ids": sf_by_title.get(title, []),
            })
        result.append({
            "question": s["input"],
            "answer": s["answers"],
            "type": s.get("type", "unknown"),
            "passages": passages,
            "n_hops": len(s.get("evidences", [])),
        })
    return result


def enrich_hotpotqa():
    """Match LongBench hotpotqa (200) with original HotpotQA (has supporting_facts)."""
    from huggingface_hub import hf_hub_download
    import pandas as pd

    # Load LongBench
    lb_path = ANALYSIS_DIR / "data" / "hotpotqa.jsonl"
    lb_samples = []
    with open(lb_path, encoding="utf-8") as f:
        for line in f:
            lb_samples.append(json.loads(line))
    print(f"  LongBench hotpotqa: {len(lb_samples)} samples")

    # Load original HotpotQA
    val_path = hf_hub_download("hotpotqa/hotpot_qa", "distractor/validation-00000-of-00001.parquet", repo_type="dataset")
    df_val = pd.read_parquet(val_path)
    # Also try train
    orig_by_q = {}
    for _, row in df_val.iterrows():
        orig_by_q[row["question"].strip()] = row
    print(f"  Original HotpotQA val: {len(df_val)} samples")

    # Match
    matched = 0
    result = []
    for s in lb_samples:
        q = s["input"].strip()
        if q not in orig_by_q:
            continue
        orig = orig_by_q[q]
        matched += 1

        # Parse structured context
        ctx_titles = orig["context"]["title"]
        ctx_sents_list = orig["context"]["sentences"]
        sf_titles_arr = orig["supporting_facts"]["title"]
        sf_sids_arr = orig["supporting_facts"]["sent_id"]

        sf_set = set()
        sf_by_title = defaultdict(list)
        for t, sid in zip(sf_titles_arr, sf_sids_arr):
            sf_set.add(t)
            sf_by_title[t].append(int(sid))

        passages = []
        for title, sents in zip(ctx_titles, ctx_sents_list):
            sents = list(sents)
            passages.append({
                "title": title,
                "text": " ".join(sents),
                "sentences": sents,
                "is_golden": title in sf_set,
                "golden_sent_ids": sf_by_title.get(title, []),
            })

        result.append({
            "question": q,
            "answer": orig["answer"],
            "type": orig.get("type", "unknown"),
            "passages": passages,
            "n_hops": len(sf_set),  # number of supporting paragraphs as proxy
        })

    print(f"  Matched: {matched}/{len(lb_samples)}")
    return result


def enrich_musique():
    """Match LongBench musique (200) with original MuSiQue (has is_supporting)."""
    from huggingface_hub import hf_hub_download

    # Load LongBench
    lb_path = ANALYSIS_DIR / "data" / "musique.jsonl"
    lb_samples = []
    with open(lb_path, encoding="utf-8") as f:
        for line in f:
            lb_samples.append(json.loads(line))
    print(f"  LongBench musique: {len(lb_samples)} samples")

    # Load original MuSiQue (dev and train)
    orig_by_q = {}
    for fname in ["musique_full_v1.0_dev.jsonl", "musique_full_v1.0_train.jsonl"]:
        path = hf_hub_download("bdsaglam/musique", fname, repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                orig_by_q[s["question"].strip()] = s
    print(f"  Original MuSiQue: {len(orig_by_q)} samples")

    # Match
    matched = 0
    result = []
    for s in lb_samples:
        q = s["input"].strip()
        if q not in orig_by_q:
            continue
        orig = orig_by_q[q]
        matched += 1

        passages = []
        for p in orig["paragraphs"]:
            sents = p["paragraph_text"].split(". ")
            passages.append({
                "title": p["title"],
                "text": p["paragraph_text"],
                "sentences": sents,
                "is_golden": p.get("is_supporting", False),
                "golden_sent_ids": list(range(len(sents))) if p.get("is_supporting", False) else [],
            })

        n_hops = len(orig.get("question_decomposition", []))
        result.append({
            "question": q,
            "answer": orig["answer"],
            "type": f"{n_hops}-hop",
            "passages": passages,
            "n_hops": n_hops,
        })

    print(f"  Matched: {matched}/{len(lb_samples)}")
    return result


MAX_SAMPLES = 200  # Subsample larger datasets to this size for feasibility


def enrich_qasper():
    """Match LongBench qasper (200) with original Qasper (has evidence paragraphs)."""
    import tarfile, urllib.request, zipfile

    # Load LongBench qasper
    from huggingface_hub import hf_hub_download
    lb_zip = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(lb_zip) as z:
        with z.open("data/qasper.jsonl") as f:
            lb_samples = [json.loads(l) for l in f]
    print(f"  LongBench qasper: {len(lb_samples)} samples")

    # Load original Qasper dev (has evidence annotations; LongBench uses dev split)
    tgz_path = ANALYSIS_DIR / "data" / "qasper_train_dev.tgz"
    if not tgz_path.exists():
        print("  Downloading Qasper train+dev set...")
        urllib.request.urlretrieve(
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
            str(tgz_path),
        )
    with tarfile.open(tgz_path, "r:gz") as tar:
        f = tar.extractfile("qasper-dev-v0.3.json")
        orig_data = json.load(f)
    print(f"  Original Qasper dev: {len(orig_data)} papers")

    # Build question → (paper_id, qa_obj) index
    orig_by_q = {}
    paper_sections = {}  # paper_id → list of (section_title, text)
    for pid, paper in orig_data.items():
        sections = []
        for sec in paper.get("full_text", []):
            sec_title = sec.get("section_name", "untitled")
            sec_text = " ".join(sec.get("paragraphs", []))
            if sec_text.strip():
                sections.append((f"{pid}::{sec_title}", sec_text))
        paper_sections[pid] = sections
        for qa in paper.get("qas", []):
            orig_by_q[qa["question"].strip()] = (pid, qa)

    # Match
    matched = 0
    result = []
    for s in lb_samples:
        q = s["input"].strip()
        if q not in orig_by_q:
            continue
        pid, qa = orig_by_q[q]
        matched += 1

        # Collect evidence section titles from all annotators
        evidence_texts = set()
        answer_text = s["answers"][0] if s["answers"] else ""
        for ann in qa.get("answers", []):
            a = ann.get("answer", {})
            for ev in a.get("evidence", []):
                if isinstance(ev, str) and ev.strip():
                    evidence_texts.add(ev.strip())
            # Free-form or extractive answer
            if not answer_text:
                answer_text = a.get("free_form_answer", "") or ""

        sections = paper_sections.get(pid, [])
        passages = []
        for sec_id, sec_text in sections:
            is_golden = any(ev in sec_text for ev in evidence_texts) if evidence_texts else False
            passages.append({
                "title": sec_id,
                "text": sec_text,
                "sentences": sec_text.split(". "),
                "is_golden": is_golden,
                "golden_sent_ids": list(range(len(sec_text.split(". ")))) if is_golden else [],
            })

        if passages:
            result.append({
                "question": q,
                "answer": answer_text,
                "type": "paper_qa",
                "passages": passages,
                "n_hops": sum(1 for p in passages if p["is_golden"]),
            })

    print(f"  Matched: {matched}/{len(lb_samples)}")
    return result


def enrich_multihoprag(mode="random"):
    """Load MultiHop-RAG (COLM 2024) — multi-hop news QA with evidence docs.

    mode:
      "random" — random 200 from valid samples (default)
      "hard"   — select 200 that maximize FusionRAG + LMCache failure
    """
    from huggingface_hub import hf_hub_download

    qa_path = hf_hub_download("yixuantt/MultiHopRAG", "MultiHopRAG.json", repo_type="dataset")
    corpus_path = hf_hub_download("yixuantt/MultiHopRAG", "corpus.json", repo_type="dataset")

    with open(qa_path, encoding="utf-8") as f:
        qa_data = json.load(f)
    with open(corpus_path, encoding="utf-8") as f:
        corpus = json.load(f)
    print(f"  MultiHop-RAG: {len(qa_data)} queries, {len(corpus)} corpus docs")

    # Index corpus by title
    corpus_by_title = {}
    for doc in corpus:
        corpus_by_title[doc["title"]] = doc.get("body", "")

    # Filter valid samples (have evidence, evidence in corpus)
    corpus_titles = set(corpus_by_title.keys())
    valid_items = []
    for item in qa_data:
        ev_titles = {ev["title"] for ev in item.get("evidence_list", [])}
        if ev_titles and ev_titles.issubset(corpus_titles):
            valid_items.append(item)
    print(f"  Valid samples: {len(valid_items)} / {len(qa_data)}")

    rng = np.random.RandomState(42)

    def _build_sample(item):
        evidence_titles = {ev["title"] for ev in item.get("evidence_list", [])}
        all_titles_in_corpus = list(corpus_by_title.keys())
        distractor_titles = [t for t in all_titles_in_corpus if t not in evidence_titles]
        rng.shuffle(distractor_titles)
        n_distractors = min(8, len(distractor_titles))
        context_titles = list(evidence_titles) + distractor_titles[:n_distractors]
        rng.shuffle(context_titles)
        passages = []
        for title in context_titles:
            text = corpus_by_title.get(title, "")
            if not text:
                continue
            passages.append({
                "title": title,
                "text": text,
                "sentences": text.split(". "),
                "is_golden": title in evidence_titles,
                "golden_sent_ids": list(range(len(text.split(". ")))) if title in evidence_titles else [],
            })
        return {
            "question": item["query"],
            "answer": item["answer"],
            "type": item.get("question_type", "unknown"),
            "passages": passages,
            "n_hops": len(evidence_titles),
        }

    if mode == "random":
        indices = rng.choice(len(valid_items), size=min(MAX_SAMPLES, len(valid_items)), replace=False)
        qa_subset = [valid_items[i] for i in sorted(indices)]
        result = [_build_sample(item) for item in qa_subset]
        print(f"  Loaded: {len(result)} samples (random {MAX_SAMPLES})")
        return result

    # ── Hard subset selection ──
    # Strategy: score every valid sample for difficulty, pick top 200.
    #
    # FusionRAG difficulty (per-question):
    #   Low GTKR = golden passages are NOT in each other's top-k → hard.
    #   We approximate with golden pairwise similarity (no embeddings yet).
    #
    # LMCache difficulty (cross-question):
    #   High golden reuse + low context stability → hard.
    #   We want questions whose golden passages are shared with many other
    #   questions, but in different contexts.
    #
    # We use a two-pass approach:
    #   Pass 1: embed corpus, compute per-question golden pairwise similarity
    #   Pass 2: greedily select questions that maximize golden reuse diversity

    print("  Hard mode: scoring all valid samples...")

    # Embed full corpus
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    all_titles = list(corpus_by_title.keys())
    all_texts = [corpus_by_title[t] for t in all_titles]
    print(f"  Embedding {len(all_titles)} corpus passages...")
    all_embeddings = model.encode(all_texts, show_progress_bar=True, normalize_embeddings=True)
    title_to_emb = {t: all_embeddings[i] for i, t in enumerate(all_titles)}

    # Pass 1: per-question golden dissimilarity (lower golden sim = harder for FusionRAG)
    question_scores = []
    for i, item in enumerate(valid_items):
        ev_titles = [ev["title"] for ev in item.get("evidence_list", [])]
        if len(ev_titles) < 2:
            # Single evidence — GTKR undefined, skip or give neutral score
            question_scores.append({"idx": i, "golden_sim": 0.5, "n_golden": 1, "ev_titles": set(ev_titles)})
            continue
        embs = np.array([title_to_emb[t] for t in ev_titles if t in title_to_emb])
        if len(embs) < 2:
            question_scores.append({"idx": i, "golden_sim": 0.5, "n_golden": len(ev_titles), "ev_titles": set(ev_titles)})
            continue
        pw = embs @ embs.T
        n = len(embs)
        pairs = [pw[a, b] for a in range(n) for b in range(a + 1, n)]
        mean_sim = float(np.mean(pairs))
        question_scores.append({"idx": i, "golden_sim": mean_sim, "n_golden": len(ev_titles), "ev_titles": set(ev_titles)})

    # Pass 2: greedy selection maximizing difficulty
    # Score = (1 - golden_sim) * n_golden_factor * reuse_diversity_bonus
    #
    # We prefer:
    #   - Low golden pairwise similarity (FusionRAG hard)
    #   - More hops (harder multi-hop)
    #   - Golden passages shared with already-selected questions but from
    #     different topic clusters (LMCache hard: high reuse, low stability)

    # Sort by FusionRAG difficulty as initial ranking
    for qs in question_scores:
        qs["fusionrag_difficulty"] = (1.0 - qs["golden_sim"]) * min(qs["n_golden"], 4) / 2.0

    # Greedy selection: pick questions that add golden reuse with context diversity
    selected = []
    selected_golden_contexts = defaultdict(list)  # golden_title -> [list of co-golden sets]
    remaining = list(range(len(question_scores)))

    # Sort initial pool by FusionRAG difficulty (hardest first)
    remaining.sort(key=lambda i: question_scores[i]["fusionrag_difficulty"], reverse=True)

    for _ in range(min(MAX_SAMPLES, len(remaining))):
        best_idx = None
        best_score = -1

        # Score top candidates (check top 500 to keep it fast)
        for ri in remaining[:500]:
            qs = question_scores[ri]
            ev_titles = qs["ev_titles"]

            # FusionRAG component: low golden similarity
            fr_score = qs["fusionrag_difficulty"]

            # LMCache component: does this question reuse golden passages
            # already selected, and in a different context?
            lm_score = 0.0
            for gt in ev_titles:
                if gt in selected_golden_contexts:
                    # This golden passage already appears — good for reuse
                    prev_contexts = selected_golden_contexts[gt]
                    # Measure how different this context is from previous
                    new_ctx_emb = np.mean([title_to_emb[t] for t in ev_titles if t in title_to_emb], axis=0)
                    new_ctx_emb = new_ctx_emb / (np.linalg.norm(new_ctx_emb) + 1e-8)
                    for prev_emb in prev_contexts:
                        ctx_sim = float(new_ctx_emb @ prev_emb)
                        # Lower similarity = more context variation = harder
                        lm_score += (1.0 - ctx_sim)

            combined = fr_score + 0.5 * lm_score
            if combined > best_score:
                best_score = combined
                best_idx = ri

        if best_idx is None:
            break

        qs = question_scores[best_idx]
        selected.append(best_idx)
        remaining.remove(best_idx)

        # Update golden context tracking
        ev_titles = qs["ev_titles"]
        ctx_emb = np.mean([title_to_emb[t] for t in ev_titles if t in title_to_emb], axis=0)
        ctx_emb = ctx_emb / (np.linalg.norm(ctx_emb) + 1e-8)
        for gt in ev_titles:
            selected_golden_contexts[gt].append(ctx_emb)

    print(f"  Selected {len(selected)} hard samples")
    result = [_build_sample(valid_items[question_scores[si]["idx"]]) for si in selected]
    print(f"  Loaded: {len(result)} samples (hard selection)")
    return result


def enrich_strategyqa():
    """Load StrategyQA — implicit multi-hop with Wikipedia evidence paragraphs."""
    import urllib.request, zipfile

    zip_path = ANALYSIS_DIR / "data" / "strategyqa.zip"
    if not zip_path.exists():
        print("  Downloading StrategyQA...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/ai2i/strategyqa/data/strategyqa_dataset.zip",
            str(zip_path),
        )

    with zipfile.ZipFile(zip_path) as z:
        with z.open("strategyqa_train.json") as f:
            train_data = json.load(f)
        with z.open("strategyqa_train_paragraphs.json") as f:
            paragraphs = json.load(f)
    print(f"  StrategyQA: {len(train_data)} questions, {len(paragraphs)} paragraphs")

    # Subsample
    rng = np.random.RandomState(42)
    indices = rng.choice(len(train_data), size=min(MAX_SAMPLES, len(train_data)), replace=False)
    subset = [train_data[i] for i in sorted(indices)]

    result = []
    for item in subset:
        # Extract evidence paragraph IDs from the nested evidence structure
        # Structure: [steps][annotators][groups] where groups are lists of para IDs
        evidence_ids = set()
        for step_evidence in item.get("evidence", []):
            for annotator_ev in step_evidence:  # each annotator
                if not isinstance(annotator_ev, list):
                    continue
                for group in annotator_ev:  # each evidence group
                    if isinstance(group, list):
                        for ev_id in group:
                            if isinstance(ev_id, str) and ev_id not in ("no_evidence", "operation"):
                                evidence_ids.add(ev_id)
                    elif isinstance(group, str) and group not in ("no_evidence", "operation"):
                        evidence_ids.add(group)

        if not evidence_ids:
            continue

        # Build passages from evidence + random distractors
        golden_passages = []
        for eid in evidence_ids:
            para = paragraphs.get(eid, {})
            text = para.get("content", "")
            if text:
                golden_passages.append({
                    "title": eid,
                    "text": text,
                    "sentences": text.split(". "),
                    "is_golden": True,
                    "golden_sent_ids": list(range(len(text.split(". ")))),
                })

        if not golden_passages:
            continue

        # Add distractors from paragraph pool
        non_evidence = [k for k in paragraphs.keys() if k not in evidence_ids]
        rng.shuffle(non_evidence)
        distractor_passages = []
        for did in non_evidence[:8]:
            para = paragraphs[did]
            text = para.get("content", "")
            if text:
                distractor_passages.append({
                    "title": did,
                    "text": text,
                    "sentences": text.split(". "),
                    "is_golden": False,
                    "golden_sent_ids": [],
                })

        passages = golden_passages + distractor_passages
        rng.shuffle(passages)

        result.append({
            "question": item["question"],
            "answer": str(item["answer"]),
            "type": "implicit_multihop",
            "passages": passages,
            "n_hops": len(item.get("decomposition", [])),
        })

    print(f"  Loaded: {len(result)} samples (subsampled to {MAX_SAMPLES})")
    return result


def enrich_iirc():
    """Load IIRC — incomplete information multi-hop QA with linked Wikipedia passages."""
    import tarfile, urllib.request

    tgz_path = ANALYSIS_DIR / "data" / "iirc.tgz"
    if not tgz_path.exists():
        print("  Downloading IIRC...")
        urllib.request.urlretrieve(
            "https://iirc-dataset.s3.us-west-2.amazonaws.com/iirc_train_dev.tgz",
            str(tgz_path),
        )

    with tarfile.open(tgz_path, "r:gz") as tar:
        f = tar.extractfile("iirc_train_dev/dev.json")
        dev_data = json.loads(f.read().decode("utf-8"))
    print(f"  IIRC dev: {len(dev_data)} articles")

    # Build a pool of all article main texts for distractors
    article_pool = {}
    for article in dev_data:
        title = article.get("title", "unknown")
        text = article.get("text", "")
        if text.strip():
            article_pool[title] = text

    # Flatten to individual questions
    all_questions = []
    for article in dev_data:
        main_text = article.get("text", "")
        main_title = article.get("title", "unknown")
        links = {l["target"]: l for l in article.get("links", [])}

        for q in article.get("questions", []):
            answer_obj = q.get("answer", {})
            answer_type = answer_obj.get("type", "")
            if answer_type not in ("span", "value"):
                continue  # skip unanswerable

            answer_spans = answer_obj.get("answer_spans", [])
            if not answer_spans:
                continue
            answer_text = answer_spans[0].get("text", "")

            # Build passages: main + linked context passages
            contexts = q.get("context", [])
            golden_passages = []
            passage_texts = {}

            # Main passage is always included
            passage_texts[main_title] = main_text

            for ctx in contexts:
                passage_name = ctx.get("passage", "main")
                ctx_text = ctx.get("text", "")
                if passage_name == "main":
                    golden_passages.append(main_title)
                elif passage_name in links:
                    link_title = passage_name
                    if link_title not in passage_texts:
                        passage_texts[link_title] = ctx_text
                    golden_passages.append(link_title)

            all_questions.append({
                "question": q["question"],
                "answer": answer_text,
                "passages_dict": passage_texts,
                "golden_titles": set(golden_passages),
                "n_hops": len(set(golden_passages)),
            })

    # Subsample
    rng = np.random.RandomState(42)
    # Filter to multi-hop only (need at least 2 golden passages for GTKR)
    multihop = [q for q in all_questions if q["n_hops"] >= 2]
    print(f"  Multi-hop questions: {len(multihop)}/{len(all_questions)}")

    if len(multihop) < MAX_SAMPLES:
        # Also include some single-hop
        singlehop = [q for q in all_questions if q["n_hops"] < 2]
        rng.shuffle(singlehop)
        subset = multihop + singlehop[:MAX_SAMPLES - len(multihop)]
    else:
        indices = rng.choice(len(multihop), size=MAX_SAMPLES, replace=False)
        subset = [multihop[i] for i in sorted(indices)]

    # Add distractors from article pool
    distractor_titles = list(article_pool.keys())

    result = []
    for item in subset:
        passages = []
        for title, text in item["passages_dict"].items():
            if not text.strip():
                continue
            passages.append({
                "title": title,
                "text": text,
                "sentences": text.split(". "),
                "is_golden": title in item["golden_titles"],
                "golden_sent_ids": list(range(len(text.split(". ")))) if title in item["golden_titles"] else [],
            })

        # Add ~8 distractor passages from other articles
        used_titles = set(item["passages_dict"].keys())
        available = [t for t in distractor_titles if t not in used_titles]
        rng.shuffle(available)
        for dt in available[:8]:
            text = article_pool[dt]
            passages.append({
                "title": dt,
                "text": text,
                "sentences": text.split(". "),
                "is_golden": False,
                "golden_sent_ids": [],
            })
        rng.shuffle(passages)

        if passages and any(p["is_golden"] for p in passages):
            result.append({
                "question": item["question"],
                "answer": item["answer"],
                "type": f"{item['n_hops']}-hop",
                "passages": passages,
                "n_hops": item["n_hops"],
            })

    print(f"  Loaded: {len(result)} samples")
    return result


# ══════════════════════════════════════════════════════════════════════
#  Embedding
# ══════════════════════════════════════════════════════════════════════


def compute_embeddings(corpus):
    from sentence_transformers import SentenceTransformer

    print("  Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    titles = sorted(corpus.keys())
    texts = [corpus[t] for t in titles]

    print(f"  Embedding {len(texts)} passages...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    title_to_idx = {t: i for i, t in enumerate(titles)}
    return titles, embeddings, title_to_idx


# ══════════════════════════════════════════════════════════════════════
#  Metrics (same as compute_easiness.py but generalized)
# ══════════════════════════════════════════════════════════════════════


def compute_all_metrics(samples, titles, embeddings, title_to_idx, top_k=10):
    sim_matrix = embeddings @ embeddings.T

    # ── FusionRAG ──
    gtkr_scores, ctko_scores, gssc_scores, atkr_scores = [], [], [], []

    for s in samples:
        golden = [p["title"] for p in s["passages"] if p["is_golden"]]
        context = [p["title"] for p in s["passages"]]

        if len(golden) >= 2:
            for gt in golden:
                if gt not in title_to_idx:
                    continue
                idx = title_to_idx[gt]
                sims = sim_matrix[idx]
                top_indices = np.argsort(sims)[::-1]
                top_k_titles = []
                for ti in top_indices:
                    if titles[ti] != gt:
                        top_k_titles.append(titles[ti])
                    if len(top_k_titles) >= top_k:
                        break
                other = set(golden) - {gt}
                if other:
                    gtkr_scores.append(len(other & set(top_k_titles)) / len(other))

            golden_idxs = [title_to_idx[t] for t in golden if t in title_to_idx]
            if len(golden_idxs) >= 2:
                ge = embeddings[golden_idxs]
                pw = ge @ ge.T
                n = len(golden_idxs)
                gssc_scores.append(np.mean([pw[a, b] for a in range(n) for b in range(a + 1, n)]))

        for ct in context:
            if ct not in title_to_idx:
                continue
            idx = title_to_idx[ct]
            sims = sim_matrix[idx]
            top_indices = np.argsort(sims)[::-1]
            top_k_titles = []
            for ti in top_indices:
                if titles[ti] != ct:
                    top_k_titles.append(titles[ti])
                if len(top_k_titles) >= top_k:
                    break
            neighbors = set(context) - {ct}
            if neighbors:
                jaccard = len(neighbors & set(top_k_titles)) / len(neighbors | set(top_k_titles))
                ctko_scores.append(jaccard)
            # ATKR: for each context chunk, what fraction of golden chunks are in its top-k?
            golden_targets = set(golden) - {ct}  # exclude self if golden
            if golden_targets:
                atkr_scores.append(len(golden_targets & set(top_k_titles)) / len(golden_targets))

    # ── LMCache ──
    chunk_apps = defaultdict(list)
    for qi, s in enumerate(samples):
        for pos, p in enumerate(s["passages"]):
            chunk_apps[p["title"]].append({"qi": qi, "pos": pos, "ctx": [pp["title"] for pp in s["passages"]]})

    reuse_counts = {t: len(apps) for t, apps in chunk_apps.items()}
    reused = {t: apps for t, apps in chunk_apps.items() if len(apps) > 1}

    reuse_dist = defaultdict(int)
    for c in reuse_counts.values():
        reuse_dist[c] += 1

    # Golden chunk reuse
    golden_chunk_set = set()
    for s in samples:
        for p in s["passages"]:
            if p["is_golden"]:
                golden_chunk_set.add(p["title"])
    golden_reuse_counts = {t: reuse_counts.get(t, 0) for t in golden_chunk_set}
    golden_reused = sum(1 for c in golden_reuse_counts.values() if c > 1)

    # Context stability
    cs_scores = []
    for title, apps in reused.items():
        if title not in title_to_idx:
            continue
        ctx_embs = []
        for app in apps:
            idxs = [title_to_idx[t] for t in app["ctx"] if t in title_to_idx and t != title]
            if idxs:
                me = embeddings[idxs].mean(axis=0)
                me = me / np.linalg.norm(me)
                ctx_embs.append(me)
        if len(ctx_embs) >= 2:
            for e in ctx_embs[1:]:
                cs_scores.append(float(ctx_embs[0] @ e))

    # Positional consistency
    pc_vars = []
    for title, apps in reused.items():
        positions = [a["pos"] for a in apps]
        if len(positions) >= 2:
            pc_vars.append(float(np.var(positions)))

    # Information concentration
    ic_scores = []
    for s in samples:
        for p in s["passages"]:
            if p["is_golden"] and p["sentences"]:
                ic_scores.append(len(p["golden_sent_ids"]) / len(p["sentences"]) if p["sentences"] else 0)

    # Type distribution
    type_dist = defaultdict(int)
    for s in samples:
        type_dist[s["type"]] += 1

    def stats(vals):
        if not vals:
            return {"mean": None, "median": None, "std": None, "n": 0}
        return {"mean": float(np.mean(vals)), "median": float(np.median(vals)), "std": float(np.std(vals)), "n": len(vals)}

    # ── Normalized / baseline-compared metrics ──
    N_corpus = len(titles)
    golden_per_q = [len([p for p in s["passages"] if p["is_golden"]]) for s in samples]
    mean_n_golden = float(np.mean(golden_per_q)) if golden_per_q else 2.0
    golden_reuse_rate = golden_reused / len(golden_chunk_set) if golden_chunk_set else 0.0

    # Random GTKR: if top-k were random draws from corpus (excluding self),
    # P(other golden in top-k) = min(k, N-1) * (n_golden-1) / (N-1)
    gtkr_random = min(top_k, N_corpus - 1) * (mean_n_golden - 1) / max(N_corpus - 1, 1)
    gtkr_random = min(gtkr_random, 1.0)

    gtkr_actual = float(np.mean(gtkr_scores)) if gtkr_scores else 0.0
    gtkr_elevation = gtkr_actual / gtkr_random if gtkr_random > 0 else float("inf")
    fes = (gtkr_actual - gtkr_random) / (1.0 - gtkr_random) if gtkr_random < 1.0 else 1.0

    # ATKR: for each context chunk, recall of golden chunks in top-k
    # Random baseline: P(golden in top-k) ≈ k * n_golden / (N-1)
    # (averaged over golden chunks seeing n_golden-1 targets and non-golden seeing n_golden)
    atkr_random = min(top_k, N_corpus - 1) * mean_n_golden / max(N_corpus - 1, 1)
    atkr_random = min(atkr_random, 1.0)

    atkr_actual = float(np.mean(atkr_scores)) if atkr_scores else 0.0
    atkr_elevation = atkr_actual / atkr_random if atkr_random > 0 else float("inf")
    atkr_fes = (atkr_actual - atkr_random) / (1.0 - atkr_random) if atkr_random < 1.0 else 1.0

    # Random GSSC: average pairwise cosine similarity of random corpus vectors
    # For unit-normalized high-dim embeddings, E[cos] ≈ 0
    # But in practice embeddings cluster, so estimate from corpus
    n_sample_pairs = min(5000, N_corpus * (N_corpus - 1) // 2)
    if N_corpus >= 2:
        rng = np.random.RandomState(42)
        rand_i = rng.randint(0, N_corpus, size=n_sample_pairs)
        rand_j = rng.randint(0, N_corpus, size=n_sample_pairs)
        mask = rand_i != rand_j
        gssc_random_vals = [float(embeddings[rand_i[x]] @ embeddings[rand_j[x]]) for x in range(n_sample_pairs) if mask[x]]
        gssc_random = float(np.mean(gssc_random_vals)) if gssc_random_vals else 0.0
    else:
        gssc_random = 0.0

    gssc_actual = float(np.mean(gssc_scores)) if gssc_scores else 0.0
    gssc_elevation = (gssc_actual - gssc_random) / (1.0 - gssc_random) if gssc_random < 1.0 else 1.0

    # LMCache Exposure Rate: probability that LMCache encounters a stale
    # cache for a golden chunk = golden_reuse_rate * context_dissimilarity
    cs_mean = float(np.mean(cs_scores)) if cs_scores else 1.0
    context_dissimilarity = 1.0 - cs_mean
    lmcache_exposure = golden_reuse_rate * context_dissimilarity
    les = 1.0 - lmcache_exposure  # 1 = easy (safe), 0 = hard (exposed)

    return {
        "fusionrag": {
            "GTKR": stats(gtkr_scores),
            "GTKR_random_baseline": round(gtkr_random, 6),
            "GTKR_elevation": round(gtkr_elevation, 1),
            "GSSC": stats(gssc_scores),
            "GSSC_random_baseline": round(gssc_random, 4),
            "GSSC_elevation": round(gssc_elevation, 4),
            "CTKO": stats(ctko_scores),
            "ATKR": stats(atkr_scores),
            "ATKR_random_baseline": round(atkr_random, 6),
            "ATKR_elevation": round(atkr_elevation, 1),
            "ATKR_normalized": round(atkr_fes, 4),
            "FusionRAG_Easiness_Score": round(fes, 4),
        },
        "lmcache": {
            "reuse_factor": {
                "total_unique_chunks": len(chunk_apps),
                "chunks_reused": len(reused),
                "reuse_rate": len(reused) / len(chunk_apps) if chunk_apps else 0,
                "max_reuse": max(reuse_counts.values()) if reuse_counts else 0,
                "mean_reuse": float(np.mean(list(reuse_counts.values()))) if reuse_counts else 0,
                "distribution": dict(sorted(reuse_dist.items())),
                "golden_chunks_total": len(golden_chunk_set),
                "golden_chunks_reused": golden_reused,
                "golden_reuse_rate": round(golden_reuse_rate, 4),
                "golden_max_reuse": max(golden_reuse_counts.values()) if golden_reuse_counts else 0,
            },
            "context_stability": stats(cs_scores),
            "context_dissimilarity": round(context_dissimilarity, 4),
            "exposure_rate": round(lmcache_exposure, 4),
            "LMCache_Easiness_Score": round(les, 4),
            "positional_consistency": {"mean_variance": float(np.mean(pc_vars)) if pc_vars else None, "n": len(pc_vars)},
        },
        "shared": {
            "information_concentration": stats(ic_scores),
            "type_distribution": dict(sorted(type_dist.items())),
            "n_samples": len(samples),
            "n_corpus": N_corpus,
            "mean_golden_per_question": round(mean_n_golden, 2),
        },
    }


# ══════════════════════════════════════════════════════════════════════
#  CDF Plot
# ══════════════════════════════════════════════════════════════════════


def plot_cdf(samples, dataset_name, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chunk_counts = defaultdict(int)
    golden_counts = defaultdict(int)
    for s in samples:
        for p in s["passages"]:
            chunk_counts[p["title"]] += 1
            if p["is_golden"]:
                golden_counts[p["title"]] += 1

    counts = sorted(chunk_counts.values(), reverse=True)
    g_counts = sorted(golden_counts.values(), reverse=True) if golden_counts else [0]

    def make_cdf(vals):
        freq = sorted(set(vals))
        cdf = [sum(1 for c in vals if c <= v) / len(vals) for v in freq]
        return freq, cdf

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    freq, cdf = make_cdf(counts)
    axes[0].step(freq, cdf, where="post", linewidth=2, color="#2196F3")
    axes[0].set_xlabel("Number of appearances")
    axes[0].set_ylabel("Fraction of chunks (CDF)")
    axes[0].set_title(f"{dataset_name}: Chunk Appearance CDF")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(counts, bins=range(1, max(counts) + 2), align="left", color="#4CAF50", edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("Number of appearances")
    axes[1].set_ylabel("Number of chunks")
    axes[1].set_title(f"{dataset_name}: Distribution (log)")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)

    g_freq, g_cdf = make_cdf(g_counts)
    axes[2].step(g_freq, g_cdf, where="post", linewidth=2, color="#FF5722", label="Golden")
    axes[2].step(freq, cdf, where="post", linewidth=2, color="#2196F3", alpha=0.5, label="All")
    axes[2].set_xlabel("Number of appearances")
    axes[2].set_ylabel("Fraction of chunks (CDF)")
    axes[2].set_title(f"{dataset_name}: Golden vs All CDF")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "chunk_frequency_cdf.png", dpi=150, bbox_inches="tight")
    print(f"  Saved {out_dir / 'chunk_frequency_cdf.png'}")


# ══════════════════════════════════════════════════════════════════════
#  Pretty print
# ══════════════════════════════════════════════════════════════════════


def print_report(metrics, dataset_name):
    fr = metrics["fusionrag"]
    lm = metrics["lmcache"]
    sh = metrics["shared"]

    print(f"\n{'=' * 70}")
    print(f"  {dataset_name} EASINESS REPORT")
    print(f"{'=' * 70}")

    print(f"\n  Samples: {sh['n_samples']}, Corpus: {sh['n_corpus']} passages")
    print(f"  Mean golden passages/question: {sh['mean_golden_per_question']}")
    print(f"  Types: {sh['type_distribution']}")

    print(f"\n  ╔══ FusionRAG Easiness ══════════════════════════════════════")
    gtkr = fr["GTKR"]
    if gtkr["mean"] is not None:
        print(f"  ║ GTKR:     {gtkr['mean']:.3f}  (random baseline: {fr['GTKR_random_baseline']:.4f})")
        print(f"  ║           → {fr['GTKR_elevation']}× elevation over chance")
    gssc = fr["GSSC"]
    if gssc["mean"] is not None:
        print(f"  ║ GSSC:     {gssc['mean']:.3f}  (random baseline: {fr['GSSC_random_baseline']:.4f})")
        print(f"  ║           → {fr['GSSC_elevation']:.2f} normalized cohesion")
    ctko = fr["CTKO"]
    if ctko["mean"] is not None:
        print(f"  ║ CTKO:     {ctko['mean']:.3f}")
    atkr = fr["ATKR"]
    if atkr["mean"] is not None:
        print(f"  ║ ATKR:     {atkr['mean']:.3f}  (random baseline: {fr['ATKR_random_baseline']:.4f})")
        print(f"  ║           → {fr['ATKR_elevation']}× elevation over chance")
        print(f"  ║           → golden recall from ALL context chunks' top-k")
    print(f"  ║ FusionRAG Easiness Score: {fr['FusionRAG_Easiness_Score']:.2f}  (0=chance, 1=perfect)")
    print(f"  ╚════════════════════════════════════════════════════════════")

    print(f"\n  ╔══ LMCache Easiness ════════════════════════════════════════")
    rf = lm["reuse_factor"]
    print(f"  ║ Unique chunks:      {rf['total_unique_chunks']}")
    print(f"  ║ Chunks reused:      {rf['chunks_reused']} ({rf['reuse_rate']:.1%})")
    print(f"  ║ Golden reuse rate:  {rf['golden_reuse_rate']:.1%}  ({rf['golden_chunks_reused']}/{rf['golden_chunks_total']})")
    print(f"  ║ Context stability:  {lm['context_stability']['mean']:.3f}" if lm['context_stability']['mean'] else "  ║ Context stability:  N/A")
    print(f"  ║ Context dissimilarity: {lm['context_dissimilarity']:.3f}")
    print(f"  ║ Exposure rate:      {lm['exposure_rate']:.4f}  (P[stale cache on golden chunk])")
    print(f"  ║ LMCache Easiness Score: {lm['LMCache_Easiness_Score']:.2f}  (1=safe, 0=exposed)")
    print(f"  ╚════════════════════════════════════════════════════════════")

    print(f"\n  ╔══ Shared ══════════════════════════════════════════════════")
    ic = sh["information_concentration"]
    if ic["mean"] is not None:
        print(f"  ║ Info concentration: {ic['mean']:.3f}")
    print(f"  ╚════════════════════════════════════════════════════════════")

    # Verdict with clear interpretation
    fes = fr["FusionRAG_Easiness_Score"]
    les = lm["LMCache_Easiness_Score"]
    elev = fr["GTKR_elevation"]

    print(f"\n  >>> VERDICT:")
    print(f"      FusionRAG: {'EASY' if fes > 0.15 else 'MODERATE' if fes > 0.05 else 'HARD'}")
    print(f"        GTKR is {elev}× above random — golden chunks cluster in retriever neighborhoods")
    print(f"      LMCache:   {'EASY' if les > 0.95 else 'MODERATE' if les > 0.80 else 'HARD'}")
    print(f"        Exposure rate {lm['exposure_rate']:.1%} — failure mode {'rarely' if lm['exposure_rate'] < 0.05 else 'sometimes' if lm['exposure_rate'] < 0.15 else 'frequently'} triggered")


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════


def run_analysis(dataset_name, enrich_fn, out_dir, top_k_values=(5, 10)):
    print(f"\n{'#' * 60}")
    print(f"  Analyzing: {dataset_name}")
    print(f"{'#' * 60}")

    out_dir.mkdir(parents=True, exist_ok=True)

    print("  Enriching...")
    samples = enrich_fn()
    if not samples:
        print("  No samples matched. Skipping.")
        return

    # Save enriched samples
    enriched_path = out_dir / f"{dataset_name}_enriched.jsonl"
    with open(enriched_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"  Saved {len(samples)} enriched samples → {enriched_path}")

    # Build corpus
    corpus = {}
    for s in samples:
        for p in s["passages"]:
            corpus[p["title"]] = p["text"]

    titles, embeddings, title_to_idx = compute_embeddings(corpus)

    all_k_metrics = {}
    for k in top_k_values:
        print(f"  Computing metrics (k={k})...")
        metrics = compute_all_metrics(samples, titles, embeddings, title_to_idx, top_k=k)
        all_k_metrics[k] = metrics
        print_report(metrics, f"{dataset_name} (k={k})")

    # Save all k results
    with open(out_dir / "easiness_stats.json", "w") as f:
        json.dump({f"k={k}": m for k, m in all_k_metrics.items()}, f, indent=2, default=str)

    plot_cdf(samples, dataset_name, out_dir)

    return all_k_metrics


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "all"

    datasets = {
        "2wikimqa": (enrich_2wikimqa, ANALYSIS_DIR / "2wikimultihopqa"),
        "hotpotqa": (enrich_hotpotqa, ANALYSIS_DIR / "hotpotqa"),
        "musique": (enrich_musique, ANALYSIS_DIR / "musique"),
        "qasper": (enrich_qasper, ANALYSIS_DIR / "qasper"),
        "multihoprag": (enrich_multihoprag, ANALYSIS_DIR / "multihoprag"),
        "multihoprag-hard": (lambda: enrich_multihoprag(mode="hard"), ANALYSIS_DIR / "multihoprag-hard"),
        "strategyqa": (enrich_strategyqa, ANALYSIS_DIR / "strategyqa"),
        "iirc": (enrich_iirc, ANALYSIS_DIR / "iirc"),
    }

    all_k_metrics = {}  # {dataset_name: {k: metrics}}
    if target == "all":
        for name, (fn, out_dir) in datasets.items():
            all_k_metrics[name] = run_analysis(name, fn, out_dir)
    elif target in datasets:
        fn, out_dir = datasets[target]
        all_k_metrics[target] = run_analysis(target, fn, out_dir)
    else:
        print(f"Unknown dataset: {target}. Choose from: {', '.join(datasets.keys())}, all")
        sys.exit(1)

    # Comparison tables for each k
    if len(all_k_metrics) > 1:
        for k in [5, 10]:
            print(f"\n{'=' * 70}")
            print(f"  CROSS-DATASET COMPARISON (k={k})")
            print(f"{'=' * 70}")
            header = f"{'Metric':<25}" + "".join(f"{n:>15}" for n in all_k_metrics.keys())
            print(f"  {header}")
            print(f"  {'-' * len(header)}")

            rows = [
                ("GTKR", lambda m: m["fusionrag"]["GTKR"]["mean"]),
                ("GTKR (random)", lambda m: m["fusionrag"]["GTKR_random_baseline"]),
                ("GTKR (×elevation)", lambda m: m["fusionrag"]["GTKR_elevation"]),
                ("GSSC", lambda m: m["fusionrag"]["GSSC"]["mean"]),
                ("GSSC (random)", lambda m: m["fusionrag"]["GSSC_random_baseline"]),
                ("FusionRAG Score", lambda m: m["fusionrag"]["FusionRAG_Easiness_Score"]),
                ("CTKO", lambda m: m["fusionrag"]["CTKO"]["mean"]),
                ("ATKR", lambda m: m["fusionrag"]["ATKR"]["mean"]),
                ("ATKR (random)", lambda m: m["fusionrag"]["ATKR_random_baseline"]),
                ("ATKR (×elevation)", lambda m: m["fusionrag"]["ATKR_elevation"]),
                ("ATKR (normalized)", lambda m: m["fusionrag"]["ATKR_normalized"]),
                ("Golden reuse rate", lambda m: m["lmcache"]["reuse_factor"]["golden_reuse_rate"]),
                ("Context stability", lambda m: m["lmcache"]["context_stability"]["mean"]),
                ("Exposure rate", lambda m: m["lmcache"]["exposure_rate"]),
                ("LMCache Score", lambda m: m["lmcache"]["LMCache_Easiness_Score"]),
                ("Info concentration", lambda m: m["shared"]["information_concentration"]["mean"]),
            ]

            for label, extract_fn in rows:
                vals = []
                for name, k_metrics in all_k_metrics.items():
                    try:
                        m = k_metrics[k]
                        v = extract_fn(m)
                        vals.append(f"{v:.4f}" if isinstance(v, float) and v is not None else str(v))
                    except Exception:
                        vals.append("N/A")
                print(f"  {label:<25}" + "".join(f"{v:>15}" for v in vals))


if __name__ == "__main__":
    main()
