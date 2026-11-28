"""Exp A5: Modern Probe & Tokenizer Sensitivity Check (Reviewers Scgf #6 & 4H4L #1).

Runs Task2Vec on exact same cached disjoint text batches across core & modern corpora using:
  - gpt2 (124M, GPT-2 BPE 50,257)
  - EleutherAI/pythia-160m (160M, GPT-NeoX BPE 50,304)
  - Qwen/Qwen2.5-0.5B (494M, 151,936 BPE, bfloat16 weights with float32 Fisher accumulation)
    (with HuggingFaceTB/SmolLM2-360M fallback if specified or OOM)
Reports corpus scores + valid batch-level CIs + Pearson r, Spearman rho, Kendall tau across probes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(THIS_DIR))

from diversity.lower_upper_div_bounds import _pick_single_non_eos_token_id, gen_lb_seq, gen_ub_seq
from diversity.task2vec import Task2Vec
import diversity.task_similarity as task_similarity
import stats_ci


def eval_probe(
    probe_id: str,
    corpora: list[str],
    cache_dir: Path,
    out_dir: Path,
    max_batches: int,
    seed: int,
    dtype_str: str = "float32",
    micro_bs: int = 8,
    tag_suffix: str = "",
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32
    tok = AutoTokenizer.from_pretrained(probe_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    probe = AutoModelForCausalLM.from_pretrained(probe_id, torch_dtype=torch_dtype).to(device)
    if getattr(probe.config, "pad_token_id", None) is None:
        probe.config.pad_token_id = tok.pad_token_id

    tag = probe_id.split("/")[-1].lower().replace(".", "_")
    res = {}
    for c in corpora:
        payload = json.loads((cache_dir / f"{c}.json").read_text())
        texts = payload["texts"]
        bs = int(payload["batch_size"])
        n_batches = min(int(payload["num_batches"]), max_batches)
        n_total = n_batches * bs
        if c in ("lb", "ub"):
            import random as _rnd
            _rnd.seed(seed)
            if c == "lb":
                fixed_lb_tok = _pick_single_non_eos_token_id(tok)
                seqs = [gen_lb_seq(tok, max_length=128, fixed_token_id=fixed_lb_tok) for _ in range(n_total)]
            else:
                seqs = [gen_ub_seq(tok, max_length=128) for _ in range(n_total)]
            ids_all = torch.stack(seqs, dim=0)
            attn_all = (ids_all != tok.pad_token_id).long()
        else:
            enc = tok(texts[:n_total], padding="max_length", max_length=128, truncation=True, return_tensors="pt")
            ids_all = enc["input_ids"]
            attn_all = enc["attention_mask"]

        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        embeddings = []
        for b in range(n_batches):
            s, e = b * bs, (b + 1) * bs
            ds_b = Dataset.from_dict({"input_ids": ids_all[s:e], "attention_mask": attn_all[s:e]}).with_format("torch")
            t2v = Task2Vec(
                probe,
                classifier_opts={"seed": seed + b, "epochs": 5},
                loader_opts={"batch_size": micro_bs, "num_workers": 0},
                ignore_index=tok.pad_token_id,
            )
            emb, _ = t2v.embed(ds_b, epochs=5)
            embeddings.append(emb)
        D = task_similarity.pdist(embeddings, distance="cosine")
        np.save(out_dir / f"{tag}_{c}_dist.npy", D)
        summ = stats_ci.summarize_distance_matrix(D, name=c, seed=seed)
        summ["elapsed_sec"] = time.time() - t0
        summ["peak_vram_mb"] = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        summ["dtype"] = dtype_str
        summ["micro_bs"] = micro_bs
        res[c] = summ
        print(f"[A5 {tag} | {c}] div={summ['mean']:.4f} [{summ['ci_jack_low']:.4f}, {summ['ci_jack_high']:.4f}] vram={summ['peak_vram_mb']:.0f}MB ({summ['elapsed_sec']:.1f}s)", flush=True)

    del probe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    (out_dir / f"a5_{tag}{tag_suffix}.json").write_text(json.dumps({"probe_id": probe_id, "dtype": dtype_str, "micro_bs": micro_bs, "corpora": res}, indent=2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--corpora", nargs="+", default=["lb", "ub", "uspto", "pubmed", "uspto_pubmed_mix", "wikitext103", "openwebtext", "c4", "fineweb", "fineweb_edu"])
    p.add_argument("--max_batches", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--probes", nargs="+", default=["gpt2", "EleutherAI/pythia-160m", "Qwen/Qwen2.5-0.5B"])
    p.add_argument("--micro_bs", type=int, default=None)
    p.add_argument("--tag_suffix", type=str, default="")
    p.add_argument("--summary_name", type=str, default="a5_summary.json")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    has_big_vram = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 30 * (1024 ** 3)
    all_res = {}
    for pr in args.probes:
        is_large = any(k in pr.lower() for k in ("0.5b", "360m", "1b"))
        dtype_str = "bfloat16" if is_large else "float32"
        micro_bs = args.micro_bs if args.micro_bs is not None else (8 if (has_big_vram or not is_large) else 4)
        all_res[pr] = eval_probe(pr, args.corpora, args.cache_dir, args.out_dir, args.max_batches, args.seed, dtype_str=dtype_str, micro_bs=micro_bs, tag_suffix=args.tag_suffix)

    # Cross-probe correlations (excluding synthetic lb/ub as optional check AND across all corpora)
    corr = {}
    probe_list = list(all_res.keys())
    real_corpora = [c for c in args.corpora if c not in ("lb", "ub")]
    for i in range(len(probe_list)):
        for j in range(i + 1, len(probe_list)):
            p1, p2 = probe_list[i], probe_list[j]
            for subset_name, cset in [("all", args.corpora), ("real_only", real_corpora)]:
                v1 = [all_res[p1][c]["mean"] for c in cset]
                v2 = [all_res[p2][c]["mean"] for c in cset]
                pr_r, pr_p = stats.pearsonr(v1, v2)
                sr_r, sr_p = stats.spearmanr(v1, v2)
                kt_r, kt_p = stats.kendalltau(v1, v2)
                corr[f"{p1}__vs__{p2}__{subset_name}"] = {
                    "n": len(cset),
                    "pearson_r": float(pr_r), "pearson_p": float(pr_p),
                    "spearman_rho": float(sr_r), "spearman_p": float(sr_p),
                    "kendall_tau": float(kt_r), "kendall_p": float(kt_p),
                }
    (args.out_dir / args.summary_name).write_text(json.dumps({"probes": all_res, "correlations": corr}, indent=2))
    print("A5 CORRELATIONS:", json.dumps(corr, indent=2), flush=True)


if __name__ == "__main__":
    main()
