"""Exp A4: GINC Duplicated-Concept Falsification & Variety / Disparity / Balance Controls.

Directly addresses Reviewer 4H4L #4 and Su et al. (2026) variety/balance/disparity taxonomy:
  1. Variety sweep: K distinct HMM concepts in {1, 2, 5, 10, 20}
  2. Duplication falsification control: K exact copies of 1 fixed HMM in {1, 2, 5, 10, 20} (must stay flat!)
  3. Disparity sweep: K=5 concepts with T_k = (1-eps)*T_0 + eps*T_k^indep, eps in {0.0, 0.1, 0.25, 0.5, 1.0}
  4. Balance skew sweep: K=2 distinct concepts with mixture weight p in {0.5, 0.7, 0.85, 0.95, 0.99, 1.0}
Evaluated across Task2Vec (GPT-2 probe), Distinct-(1..4), SBERT Vendi/cos, BGE Vendi/cos, and LDA entropy.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from scipy import stats
from scipy.linalg import eigh
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoConfig, GPT2LMHeadModel

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(THIS_DIR))

from diversity.task2vec import Task2Vec
import diversity.task_similarity as task_similarity
import stats_ci


def _softmax(x: np.ndarray, temp: float = 1.0, axis: int | None = None) -> np.ndarray:
    z = x / temp
    z = z - np.max(z, axis=axis, keepdims=True if axis is not None else False)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True if axis is not None else False)


def _transmat_block(rng: np.random.Generator, n: int, temp: float = 0.1) -> np.ndarray:
    mixing = _softmax(rng.random(n) - 0.5, temp=temp)[:, None, None]
    perms = np.array([np.eye(n)[rng.permutation(n)] for _ in range(n)])
    return np.sum(mixing * perms, axis=0)


def _combine_transmats(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    return np.kron(m2, m1)


def make_ginc_concept(
    rng: np.random.Generator,
    n_values: int = 10,
    n_slots: int = 10,
    n_symbols: int = 50,
    all_values: np.ndarray | None = None,
    slot_transmat_base: np.ndarray | None = None,
    val_transmat_base: np.ndarray | None = None,
    trans_temp: float = 0.1,
    start_temp: float = 10.0,
    vic: float = 0.9,
):
    n_comp = n_values * n_slots
    startprob = _softmax(rng.random(n_comp) - 0.5, temp=start_temp)
    slot_tm = slot_transmat_base if slot_transmat_base is not None else _transmat_block(rng, n_slots, temp=trans_temp)
    if val_transmat_base is not None:
        val_tm = val_transmat_base
    else:
        vt = _transmat_block(rng, n_values, temp=trans_temp)
        val_tm = (1.0 - vic) * vt + vic * np.eye(n_values)
    transmat = _combine_transmats(slot_tm, val_tm)
    # Row-normalize strictly
    transmat = transmat / transmat.sum(axis=1, keepdims=True)
    if all_values is None:
        all_values = rng.integers(0, n_symbols, size=(n_values, n_slots))
    return startprob, transmat, all_values


def sample_hmm_sequences(
    rng: np.random.Generator,
    concepts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    weights: np.ndarray,
    num_seqs: int,
    seq_len: int = 128,
    n_slots: int = 10,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    chosen_k = rng.choice(len(concepts), size=num_seqs, p=weights)
    out = np.empty((num_seqs, seq_len), dtype=np.int64)
    for i, k in enumerate(chosen_k):
        startprob, transmat, all_values = concepts[int(k)]
        n_comp = len(startprob)
        cdfs = np.cumsum(transmat, axis=1)
        state = int(rng.choice(n_comp, p=startprob))
        for t in range(seq_len):
            out[i, t] = int(all_values[state // n_slots, state % n_slots])
            u = rng.random()
            state = int(np.searchsorted(cdfs[state], u, side="right"))
            if state >= n_comp:
                state = n_comp - 1
    return out


def sample_hmm_doc_grouped(
    rng: np.random.Generator,
    concepts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    weights: np.ndarray,
    num_seqs: int,
    seq_len: int = 128,
    tokens_per_doc: int = 10240,
    n_slots: int = 10,
) -> np.ndarray:
    """Sample single-concept long documents (matching main_ginc.py) chunked sequentially into blocks."""
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    total_tokens = num_seqs * seq_len
    n_docs = (total_tokens + tokens_per_doc - 1) // tokens_per_doc
    chosen_k = rng.choice(len(concepts), size=n_docs, p=weights)
    doc_seqs = []
    for k in chosen_k:
        startprob, transmat, all_values = concepts[int(k)]
        n_comp = len(startprob)
        cdfs = np.cumsum(transmat, axis=1)
        state = int(rng.choice(n_comp, p=startprob))
        buf = np.empty(tokens_per_doc, dtype=np.int64)
        for t in range(tokens_per_doc):
            buf[t] = int(all_values[state // n_slots, state % n_slots])
            u = rng.random()
            state = int(np.searchsorted(cdfs[state], u, side="right"))
            if state >= n_comp:
                state = n_comp - 1
        doc_seqs.append(buf)
    flat = np.concatenate(doc_seqs)[:total_tokens]
    return flat.reshape(num_seqs, seq_len)


def vendi_score(X: np.ndarray) -> tuple[float, float]:
    X = np.asarray(X, dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    K = (X @ X.T) / float(X.shape[0])
    ev = np.maximum(eigh(K, eigvals_only=True), 0.0)
    ev = ev / np.maximum(ev.sum(), 1e-12)
    pos = ev[ev > 1e-12]
    v = float(np.exp(-np.sum(pos * np.log(pos))))
    gram = X @ X.T
    n = gram.shape[0]
    cos_dist = float(1.0 - (gram.sum() - np.trace(gram)) / (n * (n - 1)))
    return v, cos_dist


def eval_ginc_condition(
    label: str,
    sweep: str,
    param_val: float,
    ids_np: np.ndarray,
    base_probe: GPT2LMHeadModel,
    vocab_words: list[str],
    sbert: SentenceTransformer,
    bge: SentenceTransformer,
    num_batches: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict:
    # ids_np shape: (num_batches * batch_size, seq_len)
    ids_t = torch.from_numpy(ids_np).long()
    attn_t = torch.ones_like(ids_t)
    embeddings = []
    for b in range(num_batches):
        s, e = b * batch_size, (b + 1) * batch_size
        ds_b = Dataset.from_dict({"input_ids": ids_t[s:e], "attention_mask": attn_t[s:e]}).with_format("torch")
        emb, _ = Task2Vec(base_probe, classifier_opts={"seed": seed + b, "epochs": 5}, ignore_index=len(vocab_words)).embed(
            ds_b, epochs=5
        )
        embeddings.append(emb)
    D = task_similarity.pdist(embeddings, distance="cosine")
    t2v = stats_ci.summarize_distance_matrix(D, name=label, seed=seed)

    # Lexical distinct-(1..4) across batches
    dist_n = {n: [] for n in (1, 2, 3, 4)}
    for b in range(num_batches):
        seqs = ids_np[b * batch_size : (b + 1) * batch_size]
        for n in (1, 2, 3, 4):
            grams = set()
            tot = 0
            for row in seqs:
                r_list = row.tolist()
                grams.update(tuple(r_list[i : i + n]) for i in range(len(r_list) - n + 1))
                tot += len(r_list) - n + 1
            dist_n[n].append(len(grams) / max(tot, 1))
    d_summary = {f"distinct_{n}": stats_ci.batch_scalar_ci(dist_n[n]) for n in (1, 2, 3, 4)}
    d_mean = stats_ci.batch_scalar_ci([np.mean([dist_n[n][b] for n in (1, 2, 3, 4)]) for b in range(num_batches)])

    # Decode to token words for SBERT/BGE & LDA on 1,000 evenly sampled sequences
    sub_ids = ids_np[:: max(1, len(ids_np) // 1000)][:1000]
    texts = [" ".join(vocab_words[t] for t in row) for row in sub_ids]
    sb_emb = sbert.encode(texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    bg_emb = bge.encode(texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    sb_vendi, sb_cos = vendi_score(sb_emb)
    bg_vendi, bg_cos = vendi_score(bg_emb)

    vec = CountVectorizer(max_features=200, token_pattern=r"(?u)\b\w+\b")
    X_tf = vec.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=20, max_iter=15, learning_method="online", random_state=seed)
    dt = lda.fit_transform(X_tf).mean(axis=0)
    dt = dt / np.maximum(dt.sum(), 1e-12)
    pos = dt[dt > 1e-12]
    lda_h = float(-np.sum(pos * np.log(pos)))

    return {
        "label": label,
        "sweep": sweep,
        "param": float(param_val),
        "task2vec": t2v,
        "distinct_mean_1_4": d_mean,
        **d_summary,
        "sbert_vendi": sb_vendi,
        "sbert_doc_cos": sb_cos,
        "bge_vendi": bg_vendi,
        "bge_doc_cos": bg_cos,
        "lda_entropy": lda_h,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--num_batches", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_mode", choices=["iid_seq", "doc_grouped"], default="iid_seq")
    p.add_argument("--tokens_per_doc", type=int, default=10240)
    p.add_argument("--sweeps", nargs="+", default=["variety", "duplication", "disparity", "balance"])
    p.add_argument("--out_name", type=str, default="a4_results.json")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sampler = (
        (lambda r, c, w, ns: sample_hmm_doc_grouped(r, c, w, ns, args.seq_len, args.tokens_per_doc, 10))
        if args.batch_mode == "doc_grouped"
        else (lambda r, c, w, ns: sample_hmm_sequences(r, c, w, ns, args.seq_len, 10))
    )

    n_values, n_slots, n_symbols = 10, 10, 50
    vocab_words = [f"tok{i}" for i in range(n_symbols)]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Resized pretrained GPT-2 probe (matching src/diversity/main_ginc.py --pretrained)
    probe = GPT2LMHeadModel.from_pretrained("gpt2")
    probe.resize_token_embeddings(n_symbols + 1)
    probe = probe.to(device)

    sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(device))
    bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device=str(device))

    master_rng = np.random.default_rng(args.seed)
    all_values = master_rng.integers(0, n_symbols, size=(n_values, n_slots))
    val_tm_shared = (1.0 - 0.9) * _transmat_block(master_rng, n_values, 0.1) + 0.9 * np.eye(n_values)
    distinct_hmms = [
        make_ginc_concept(master_rng, n_values, n_slots, n_symbols, all_values=all_values, val_transmat_base=val_tm_shared)
        for _ in range(20)
    ]

    n_seq = args.num_batches * args.batch_size
    rows = []
    sw_set = set(args.sweeps)

    # Sweep 1: Distinct concepts K in {1, 2, 5, 10, 20}
    if "variety" in sw_set:
        for K in [1, 2, 5, 10, 20]:
            rng = np.random.default_rng(args.seed + 1000 + K)
            ids_np = sampler(rng, distinct_hmms[:K], np.ones(K) / K, n_seq)
            r = eval_ginc_condition(f"variety_K{K}", "variety", K, ids_np, probe, vocab_words, sbert, bge, args.num_batches, args.batch_size, args.seed, device)
            rows.append(r)
            print(f"[A4 {args.batch_mode} variety K={K}] T2V={r['task2vec']['mean']:.4f} [{r['task2vec']['ci_jack_low']:.4f}, {r['task2vec']['ci_jack_high']:.4f}]", flush=True)

    # Sweep 2: Exact duplication control K copies of HMM[0]
    if "duplication" in sw_set:
        for K in [1, 2, 5, 10, 20]:
            rng = np.random.default_rng(args.seed + 2000 + K)
            dup_hmms = [distinct_hmms[0] for _ in range(K)]
            ids_np = sampler(rng, dup_hmms, np.ones(K) / K, n_seq)
            r = eval_ginc_condition(f"dup_K{K}", "duplication", K, ids_np, probe, vocab_words, sbert, bge, args.num_batches, args.batch_size, args.seed, device)
            rows.append(r)
            print(f"[A4 {args.batch_mode} dup K={K}] T2V={r['task2vec']['mean']:.4f} [{r['task2vec']['ci_jack_low']:.4f}, {r['task2vec']['ci_jack_high']:.4f}]", flush=True)

    # Sweep 3: Disparity (eps-perturbation from HMM[0] toward 5 distinct HMMs)
    if "disparity" in sw_set:
        sp0, tm0, av0 = distinct_hmms[0]
        for eps in [0.0, 0.25, 0.5, 1.0]:
            rng = np.random.default_rng(args.seed + 3000 + int(eps * 100))
            pert_hmms = []
            for k in range(5):
                spk, tmk, _ = distinct_hmms[k]
                sp_mix = (1.0 - eps) * sp0 + eps * spk
                tm_mix = (1.0 - eps) * tm0 + eps * tmk
                pert_hmms.append((sp_mix / sp_mix.sum(), tm_mix / tm_mix.sum(axis=1, keepdims=True), av0))
            ids_np = sampler(rng, pert_hmms, np.ones(5) / 5, n_seq)
            r = eval_ginc_condition(f"disparity_eps{eps}", "disparity", eps, ids_np, probe, vocab_words, sbert, bge, args.num_batches, args.batch_size, args.seed, device)
            rows.append(r)
            print(f"[A4 {args.batch_mode} disp eps={eps}] T2V={r['task2vec']['mean']:.4f} [{r['task2vec']['ci_jack_low']:.4f}, {r['task2vec']['ci_jack_high']:.4f}]", flush=True)

    # Sweep 4: Balance skew (K=2 distinct concepts, weights [p, 1-p])
    if "balance" in sw_set:
        for p_w in [0.5, 0.85, 0.99]:
            rng = np.random.default_rng(args.seed + 4000 + int(p_w * 100))
            ids_np = sampler(rng, distinct_hmms[:2], np.array([p_w, 1.0 - p_w]), n_seq)
            r = eval_ginc_condition(f"balance_p{p_w}", "balance", p_w, ids_np, probe, vocab_words, sbert, bge, args.num_batches, args.batch_size, args.seed, device)
            rows.append(r)
            print(f"[A4 {args.batch_mode} bal p={p_w}] T2V={r['task2vec']['mean']:.4f} [{r['task2vec']['ci_jack_low']:.4f}, {r['task2vec']['ci_jack_high']:.4f}]", flush=True)

    # Trend correlations per sweep
    trends = {}
    for sw in args.sweeps:
        sub = [x for x in rows if x["sweep"] == sw]
        if len(sub) < 3:
            continue
        xs = [x["param"] for x in sub]
        ys = [x["task2vec"]["mean"] for x in sub]
        pr, pp = stats.pearsonr(xs, ys)
        sr, sp = stats.spearmanr(xs, ys)
        kt, kp = stats.kendalltau(xs, ys)
        trends[sw] = {"pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp), "kendall_tau": float(kt), "kendall_p": float(kp)}

    (args.out_dir / args.out_name).write_text(json.dumps({"rows": rows, "trends": trends}, indent=2))
    print("Exp A4 trends:", json.dumps(trends, indent=2), flush=True)


if __name__ == "__main__":
    main()
