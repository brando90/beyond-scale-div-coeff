"""Exp A3: Same-data batch-construction sensitivity control (Reviewer 4H4L #2).

Holds exact 25,600 documents (12,800 USPTO + 12,800 PubMed), N=50 batches x 512,
max_len=128, probe=gpt2, and seed fixed; varies ONLY how documents are grouped into batches:
  1. uniform_interleaved: uniformly shuffled (~50/50 USPTO+PubMed per batch)
  2. source_homogeneous: 25 pure-USPTO batches + 25 pure-PubMed batches (+ cross/within split)
  3. length_sorted: sorted by GPT-2 token length, chunked sequentially into 50 batches
  4. semantic_clustered: embedded by SBERT all-MiniLM-L6-v2, sorted along 1D PCA/cluster order into 50 batches
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(THIS_DIR))

from diversity.task2vec import Task2Vec
import diversity.task_similarity as task_similarity
import stats_ci


def eval_batching(
    name: str,
    ordered_texts: list[str],
    ordered_sources: list[str],
    tok,
    probe,
    device,
    num_batches: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> dict:
    n_total = num_batches * batch_size
    enc = tok(ordered_texts[:n_total], padding="max_length", max_length=128, truncation=True, return_tensors="pt")
    ids_all = enc["input_ids"]
    attn_all = enc["attention_mask"]

    embeddings = []
    batch_uspto_fracs = []
    batch_mean_lens = []
    for b in range(num_batches):
        s, e = b * batch_size, (b + 1) * batch_size
        ds_b = Dataset.from_dict({"input_ids": ids_all[s:e], "attention_mask": attn_all[s:e]}).with_format("torch")
        emb, _ = Task2Vec(probe, classifier_opts={"seed": seed + b, "epochs": 5}, ignore_index=tok.pad_token_id).embed(
            ds_b, epochs=5
        )
        embeddings.append(emb)
        srcs = ordered_sources[s:e]
        batch_uspto_fracs.append(sum(1 for x in srcs if x == "uspto") / len(srcs))
        batch_mean_lens.append(float(attn_all[s:e].sum(dim=1).float().mean().item()))

    D = task_similarity.pdist(embeddings, distance="cosine")
    np.save(out_dir / f"a3_{name}_dist.npy", D)
    summary = stats_ci.summarize_distance_matrix(D, name=name, seed=seed)
    summary["uspto_frac_min_max"] = [float(min(batch_uspto_fracs)), float(max(batch_uspto_fracs))]
    summary["token_len_mean_min_max"] = [float(min(batch_mean_lens)), float(max(batch_mean_lens))]
    if name == "source_homogeneous":
        half = num_batches // 2
        D_uu = D[:half, :half]
        D_pp = D[half:, half:]
        D_up = D[:half, half:]
        summary["within_uspto"] = stats_ci.summarize_distance_matrix(D_uu, name="within_uspto", seed=seed)
        summary["within_pubmed"] = stats_ci.summarize_distance_matrix(D_pp, name="within_pubmed", seed=seed)
        summary["cross_uspto_pubmed_mean"] = float(D_up.mean())
    return summary, D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--num_batches", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--conditions", nargs="+", default=["uniform_interleaved", "source_homogeneous", "length_sorted", "semantic_clustered"])
    p.add_argument("--out_name", type=str, default="a3_results.json")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    half_n = (args.num_batches * args.batch_size) // 2
    u_texts = json.loads((args.cache_dir / "uspto.json").read_text())["texts"][:half_n]
    p_texts = json.loads((args.cache_dir / "pubmed.json").read_text())["texts"][:half_n]
    all_texts = u_texts + p_texts
    all_sources = ["uspto"] * half_n + ["pubmed"] * half_n
    n_total = len(all_texts)

    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Compute exact un-truncated token lengths (up to 512 for fast sorting) & SBERT PC1 coordinates
    lens = [len(tok.encode(t, truncation=False)) for t in all_texts]
    st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(device))
    sbert_emb = st_model.encode(all_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    pc1 = PCA(n_components=1, random_state=args.seed).fit_transform(sbert_emb).ravel()
    del st_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rng = random.Random(args.seed + 101)
    idx_uniform = list(range(n_total))
    rng.shuffle(idx_uniform)
    idx_source = list(range(n_total))  # first half USPTO, second half PubMed
    idx_length = sorted(range(n_total), key=lambda i: lens[i])
    idx_semantic = sorted(range(n_total), key=lambda i: pc1[i])

    probe = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    configs = [
        ("uniform_interleaved", idx_uniform),
        ("source_homogeneous", idx_source),
        ("length_sorted", idx_length),
        ("semantic_clustered", idx_semantic),
    ]
    configs = [(n, perm) for n, perm in configs if n in set(args.conditions)]
    results = {}
    dist_mats = {}
    for cname, perm in configs:
        ord_texts = [all_texts[i] for i in perm]
        ord_srcs = [all_sources[i] for i in perm]
        res, D = eval_batching(
            cname, ord_texts, ord_srcs, tok, probe, device, args.num_batches, args.batch_size, args.seed, args.out_dir
        )
        results[cname] = res
        dist_mats[cname] = D
        print(f"[A3 {cname}] div={res['mean']:.4f} jack95=[{res['ci_jack_low']:.4f}, {res['ci_jack_high']:.4f}]", flush=True)

    # Contrasts relative to uniform_interleaved (when uniform_interleaved was run in same call; cross-split contrasts computed by analyzer)
    contrasts = {}
    if "uniform_interleaved" in dist_mats:
        for cname in ("source_homogeneous", "length_sorted", "semantic_clustered"):
            if cname in dist_mats:
                contrasts[f"{cname}_minus_uniform"] = stats_ci.two_sample_u_stat_diff(
                    dist_mats[cname], dist_mats["uniform_interleaved"], seed=args.seed
                )

    out = {"num_batches": args.num_batches, "batch_size": args.batch_size, "n_docs": n_total, "conditions": results, "contrasts": contrasts}
    (args.out_dir / args.out_name).write_text(json.dumps(out, indent=2))
    print("Saved Exp A3 results.", flush=True)


if __name__ == "__main__":
    main()
