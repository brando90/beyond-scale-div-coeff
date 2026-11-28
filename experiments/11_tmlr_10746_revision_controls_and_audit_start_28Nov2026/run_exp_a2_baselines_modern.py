"""Exp A2: Matched-batch comparison across Task2Vec, SBERT, BGE, GPT-2 emb, Vendi, RKE, Distinct-n, LDA + timing + seed variance."""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from scipy.linalg import eigh
from scipy.spatial.distance import pdist as sp_pdist, squareform
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(THIS_DIR))

from diversity.task2vec import Task2Vec
import diversity.task_similarity as task_similarity
import stats_ci


def _get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def vendi_and_rke(embeddings: np.ndarray) -> tuple[float, float]:
    """Vendi Score (q=1) and Renyi Kernel Entropy (q=2) on L2-normalized embedding cosine kernel K/n."""
    X = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    n = X.shape[0]
    K = (X @ X.T) / float(n)
    evals = eigh(K, eigvals_only=True)
    evals = np.maximum(evals, 0.0)
    s = evals.sum()
    if s > 0:
        evals = evals / s
    pos = evals[evals > 1e-12]
    vendi = float(np.exp(-np.sum(pos * np.log(pos))))
    tr_k2 = float(np.sum(evals ** 2))
    rke = float(1.0 / max(tr_k2, 1e-12))
    return vendi, rke


def distinct_ngram_and_entropy(token_id_lists: list[list[int]], pad_id: int) -> dict:
    unigrams = []
    ngram_ratios = {1: [], 2: [], 3: [], 4: []}
    counts_all = {n: collections.Counter() for n in (1, 2, 3, 4)}
    totals_all = {n: 0 for n in (1, 2, 3, 4)}
    for seq in token_id_lists:
        clean = [t for t in seq if t != pad_id]
        unigrams.extend(clean)
        for n in (1, 2, 3, 4):
            if len(clean) >= n:
                grams = [tuple(clean[i : i + n]) for i in range(len(clean) - n + 1)]
                counts_all[n].update(grams)
                totals_all[n] += len(grams)
    out = {}
    for n in (1, 2, 3, 4):
        out[f"distinct_{n}"] = float(len(counts_all[n]) / max(totals_all[n], 1))
    out["distinct_mean_1_4"] = float(np.mean([out[f"distinct_{n}"] for n in (1, 2, 3, 4)]))
    # Unigram Shannon entropy (nats)
    uc = counts_all[1]
    ut = max(totals_all[1], 1)
    probs = np.array([c / ut for c in uc.values()], dtype=np.float64)
    out["unigram_entropy"] = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    return out


def lda_topic_entropy(texts: list[str], n_topics: int = 20, seed: int = 42) -> dict:
    # Fit on non-empty documents (fallback for synthetic token-id strings where whitespace tokens represent IDs)
    vec = CountVectorizer(max_features=5000, min_df=2, token_pattern=r"(?u)\b\w+\b")
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return {"lda_entropy": 0.0, "lda_eff_topics": 1.0}
    if X.shape[1] < 2:
        return {"lda_entropy": 0.0, "lda_eff_topics": 1.0}
    lda = LatentDirichletAllocation(
        n_components=min(n_topics, max(2, X.shape[1])),
        max_iter=15,
        learning_method="online",
        random_state=seed,
        n_jobs=1,
    )
    doc_topic = lda.fit_transform(X)
    mean_topic = doc_topic.mean(axis=0)
    mean_topic = mean_topic / np.maximum(mean_topic.sum(), 1e-12)
    pos = mean_topic[mean_topic > 1e-12]
    h = float(-np.sum(pos * np.log(pos)))
    return {"lda_entropy": h, "lda_eff_topics": float(np.exp(h))}


def compute_sentence_encoder_metrics(
    texts: list[str],
    batch_size: int,
    num_batches: int,
    model_name: str,
    prefix: str,
    device_str: str,
    doc_subsample_per_batch: int = 10,
) -> tuple[dict, float, float]:
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    st_model = SentenceTransformer(model_name, device=device_str)
    # Encode up to 128 docs per batch (<= 6,400 docs total, fast ~5-15s/corpus while covering every batch evenly)
    per_batch_cap = min(batch_size, 128)
    selected_texts = []
    batch_slices = []
    idx = 0
    for b in range(num_batches):
        chunk = texts[b * batch_size : b * batch_size + per_batch_cap]
        selected_texts.extend(chunk)
        batch_slices.append((idx, idx + len(chunk)))
        idx += len(chunk)
    embs = st_model.encode(selected_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    embs = np.asarray(embs, dtype=np.float32)

    # Batch centroids -> batch-pair cosine distance + jackknife/bootstrap CI
    centroids = np.vstack([embs[s:e].mean(axis=0) for s, e in batch_slices])
    centroids = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    D_batch = squareform(sp_pdist(centroids, metric="cosine"))
    centroid_ci = stats_ci.summarize_distance_matrix(D_batch, name=f"{prefix}_batch_cos")

    # Within-batch doc cosine distance + Vendi (q=1) + RKE (q=2), summarized across the N independent batches
    doc_cos_vals, vendi_vals, rke_vals = [], [], []
    for s, e in batch_slices:
        B_emb = embs[s:e]
        gram = B_emb @ B_emb.T
        n = gram.shape[0]
        mean_cos_dist = float(1.0 - (gram.sum() - np.trace(gram)) / (n * (n - 1)))
        doc_cos_vals.append(mean_cos_dist)
        v, r = vendi_and_rke(B_emb)
        vendi_vals.append(v)
        rke_vals.append(r)

    # Pooled Vendi & doc-cos over evenly strided 1000 docs (50 batches x 20 docs) for direct comparability with static baselines
    pool_idx = [s + j for s, e in batch_slices for j in range(min(doc_subsample_per_batch, e - s))]
    pool_emb = embs[pool_idx]
    pool_vendi, pool_rke = vendi_and_rke(pool_emb)
    gram_pool = pool_emb @ pool_emb.T
    np_docs = gram_pool.shape[0]
    pool_doc_cos = float(1.0 - (gram_pool.sum() - np.trace(gram_pool)) / (np_docs * (np_docs - 1)))

    elapsed = time.time() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    del st_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res = {
        f"{prefix}_batch_cos": centroid_ci,
        f"{prefix}_doc_cos_batch_ci": stats_ci.batch_scalar_ci(doc_cos_vals),
        f"{prefix}_vendi_batch_ci": stats_ci.batch_scalar_ci(vendi_vals),
        f"{prefix}_rke_batch_ci": stats_ci.batch_scalar_ci(rke_vals),
        f"{prefix}_pooled1000_doc_cos": pool_doc_cos,
        f"{prefix}_pooled1000_vendi": pool_vendi,
        f"{prefix}_pooled1000_rke": pool_rke,
    }
    return res, elapsed, peak_mb


def compute_gpt2_hidden_metrics(token_ids_tensor: torch.Tensor, attn_tensor: torch.Tensor, batch_size: int, num_batches: int, device: torch.device) -> tuple[dict, float, float]:
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    model.eval()
    per_batch_cap = min(batch_size, 64)
    embs = []
    batch_slices = []
    idx = 0
    with torch.no_grad():
        for b in range(num_batches):
            s = b * batch_size
            ids_b = token_ids_tensor[s : s + per_batch_cap].to(device)
            msk_b = attn_tensor[s : s + per_batch_cap].to(device)
            out = model.transformer(input_ids=ids_b, attention_mask=msk_b).last_hidden_state
            # Mean pool non-pad tokens
            m_float = msk_b.unsqueeze(-1).float()
            pooled = (out * m_float).sum(dim=1) / torch.clamp(m_float.sum(dim=1), min=1.0)
            pooled = torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
            embs.append(pooled)
            batch_slices.append((idx, idx + len(pooled)))
            idx += len(pooled)
    all_emb = np.vstack(embs)
    centroids = np.vstack([all_emb[s:e].mean(axis=0) for s, e in batch_slices])
    centroids = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    D_batch = squareform(sp_pdist(centroids, metric="cosine"))
    centroid_ci = stats_ci.summarize_distance_matrix(D_batch, name="gpt2_emb_batch_cos")

    doc_cos_vals, vendi_vals = [], []
    for s, e in batch_slices:
        B_emb = all_emb[s:e]
        gram = B_emb @ B_emb.T
        n = gram.shape[0]
        doc_cos_vals.append(float(1.0 - (gram.sum() - np.trace(gram)) / (n * (n - 1))))
        v, _ = vendi_and_rke(B_emb)
        vendi_vals.append(v)

    pool_idx = [s + j for s, e in batch_slices for j in range(min(10, e - s))]
    pool_emb = all_emb[pool_idx]
    pool_vendi, _ = vendi_and_rke(pool_emb)
    elapsed = time.time() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "gpt2_emb_batch_cos": centroid_ci,
        "gpt2_emb_doc_cos_batch_ci": stats_ci.batch_scalar_ci(doc_cos_vals),
        "gpt2_emb_vendi_batch_ci": stats_ci.batch_scalar_ci(vendi_vals),
        "gpt2_emb_pooled_vendi": pool_vendi,
    }, elapsed, peak_mb


def run_corpus(corpus: str, cache_dir: Path, out_dir: Path, max_batches: int | None, seed: int, skip_baselines: bool = False):
    payload = json.loads((cache_dir / f"{corpus}.json").read_text())
    texts = payload["texts"]
    batch_size = int(payload["batch_size"])
    num_batches = int(payload["num_batches"]) if max_batches is None else min(int(payload["num_batches"]), max_batches)
    n_total = num_batches * batch_size
    texts = texts[:n_total]

    device = _get_device()
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # 1. Tokenization timing
    t_tok0 = time.time()
    if "input_ids" in payload:
        ids_all = torch.tensor(payload["input_ids"][:n_total], dtype=torch.long)
        attn_all = (ids_all != tok.pad_token_id).long()
    else:
        enc = tok(texts, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
        ids_all = enc["input_ids"]
        attn_all = enc["attention_mask"]
    t_tok = time.time() - t_tok0

    # 2. Task2Vec (GPT-2 probe) with stage timing & peak VRAM
    probe = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    embeddings = []
    losses = []
    t_ft_total = 0.0
    t_fim_total = 0.0
    for b in range(num_batches):
        s, e = b * batch_size, (b + 1) * batch_size
        ds_b = Dataset.from_dict({"input_ids": ids_all[s:e], "attention_mask": attn_all[s:e]}).with_format("torch")
        t2v = Task2Vec(
            probe,
            classifier_opts={"seed": seed + b, "epochs": 5},
            ignore_index=tok.pad_token_id,
        )
        s_seed = int(seed + b)
        torch.manual_seed(s_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s_seed)
        t_a = time.time()
        loss = t2v._finetune_classifier(ds_b, classifier_opts=t2v.classifier_opts, epochs=5)
        t_ft_total += time.time() - t_a

        t_b = time.time()
        t2v.compute_fisher(ds_b)
        emb = t2v.extract_embedding(t2v.model)
        t_fim_total += time.time() - t_b

        embeddings.append(emb)
        losses.append(loss)

    t_p0 = time.time()
    D_t2v = task_similarity.pdist(embeddings, distance="cosine")
    t_pdist = time.time() - t_p0
    t2v_peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    del probe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hess_mat = np.vstack([e.hessian for e in embeddings])
    np.save(out_dir / f"{corpus}_seed{seed}_t2v_dist.npy", D_t2v)
    np.save(out_dir / f"{corpus}_seed{seed}_t2v_hess.npy", hess_mat)
    t2v_summary = stats_ci.summarize_distance_matrix(D_t2v, name=corpus, seed=seed)

    result = {
        "corpus": corpus,
        "seed": seed,
        "num_batches": num_batches,
        "batch_size": batch_size,
        "task2vec": t2v_summary,
        "task2vec_final_loss_mean": float(np.mean([x for x in losses if x is not None])),
        "timing_sec": {
            "tokenize": t_tok,
            "task2vec_head_ft": t_ft_total,
            "task2vec_mc_fisher": t_fim_total,
            "task2vec_pdist": t_pdist,
            "task2vec_total": t_tok + t_ft_total + t_fim_total + t_pdist,
        },
        "vram_mb": {"task2vec_peak": t2v_peak_mb},
    }

    if not skip_baselines:
        dev_str = str(device)
        # 3. SBERT & BGE
        sbert_res, t_sbert, v_sbert = compute_sentence_encoder_metrics(
            texts, batch_size, num_batches, "sentence-transformers/all-MiniLM-L6-v2", "sbert", dev_str
        )
        bge_res, t_bge, v_bge = compute_sentence_encoder_metrics(
            texts, batch_size, num_batches, "BAAI/bge-base-en-v1.5", "bge", dev_str
        )
        # 4. GPT-2 hidden states
        g2_res, t_g2, v_g2 = compute_gpt2_hidden_metrics(ids_all, attn_all, batch_size, num_batches, device)
        # 5. Distinct-n + token entropy across batches
        t_lex0 = time.time()
        ids_list = ids_all.tolist()
        lex_per_batch = [
            distinct_ngram_and_entropy(ids_list[b * batch_size : (b + 1) * batch_size], tok.pad_token_id)
            for b in range(num_batches)
        ]
        lex_summary = {k: stats_ci.batch_scalar_ci([row[k] for row in lex_per_batch]) for k in lex_per_batch[0]}
        t_lex = time.time() - t_lex0
        # 6. LDA topic entropy on a strided 5,000-doc subsample (100/batch for 50 batches)
        t_lda0 = time.time()
        lda_docs = [texts[b * batch_size + j] for b in range(num_batches) for j in range(min(100, batch_size))]
        lda_res = lda_topic_entropy(lda_docs, n_topics=20, seed=seed)
        t_lda = time.time() - t_lda0

        result.update(sbert_res)
        result.update(bge_res)
        result.update(g2_res)
        result["lexical"] = lex_summary
        result["lda"] = lda_res
        result["timing_sec"].update({
            "sbert": t_sbert,
            "bge": t_bge,
            "gpt2_emb": t_g2,
            "distinct_n": t_lex,
            "lda": t_lda,
        })
        result["vram_mb"].update({"sbert_peak": v_sbert, "bge_peak": v_bge, "gpt2_emb_peak": v_g2})

    out_path = out_dir / f"{corpus}_seed{seed}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(
        f"[DONE] {corpus} (seed={seed}): T2V={t2v_summary['mean']:.4f} "
        f"jack95=[{t2v_summary['ci_jack_low']:.4f}, {t2v_summary['ci_jack_high']:.4f}] "
        f"time={result['timing_sec']['task2vec_total']:.1f}s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--corpora", nargs="+", required=True)
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--skip_baselines", action="store_true")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for corpus in args.corpora:
        for i, seed in enumerate(args.seeds):
            run_corpus(
                corpus,
                args.cache_dir,
                args.out_dir,
                args.max_batches,
                seed=seed,
                skip_baselines=(args.skip_baselines or i > 0),
            )


if __name__ == "__main__":
    main()
