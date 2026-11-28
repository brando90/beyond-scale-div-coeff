"""Exp A6: Balanced MMLU Domain-Slice CE Decomposition + Forensic Inspection of Corrupt Mix Checkpoints.

Fixes exp 08's failure (C4-val was 98% general web text) by evaluating authentic UDACA/ GPT-2
checkpoint triplets across 4 balanced MMLU domain slices:
  - MED (medical/bio subjects)
  - LAW_BUS (law & business)
  - STEM (math, physics, CS, engineering, chemistry)
  - HUMANITIES (history, philosophy, sociology, world religions, misc)
Also forensically checks UDACA/gpt2-204M-USPTOandPubMedAbs & UDACA/gpt2-810M-2.2B-USPTOAndPubMedAbs
weight integrity and (if healthy + lm-eval available) evaluates them directly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import stats_ci

SLICES = {
    "MED": ["anatomy", "clinical_knowledge", "college_biology", "college_medicine", "medical_genetics", "professional_medicine", "virology"],
    "LAW_BUS": ["international_law", "jurisprudence", "professional_law", "business_ethics", "management", "marketing"],
    "STEM": ["abstract_algebra", "college_chemistry", "college_computer_science", "college_mathematics", "college_physics", "electrical_engineering", "machine_learning"],
    "HUMANITIES": ["high_school_world_history", "philosophy", "sociology", "world_religions", "miscellaneous"],
}

MODELS = [
    ("51M-557M", "USPTO", 0.158, "UDACA/gpt2-51M-557M-USPTO"),
    ("51M-557M", "PubMed", 0.168, "UDACA/gpt2-51M-557M-PubMedAbs"),
    ("51M-557M", "Mix", 0.195, "UDACA/gpt2-51M-557M-USPTOAndPubMedAbs"),
    ("51M-1.31B", "USPTO", 0.158, "UDACA/gpt2-51M-1.31B-USPTO"),
    ("51M-1.31B", "PubMed", 0.168, "UDACA/gpt2-51M-1.31B-PubMedAbs"),
    ("51M-1.31B", "Mix", 0.195, "UDACA/gpt2-51M-1.31B-USPTOAndPubMedAbs"),
    ("117M-2.2B", "USPTO", 0.158, "UDACA/gpt2-117M-2.2B-USPTO"),
    ("117M-2.2B", "PubMed", 0.168, "UDACA/gpt2-117M-2.2B-PubMedAbs"),
    ("117M-2.2B", "Mix", 0.195, "UDACA/gpt2-117M-2.2B-USPTOAndPubMedAbs"),
    ("204M-1.31B", "USPTO", 0.158, "UDACA/gpt2-204M-USPTO"),
    ("204M-1.31B", "PubMed", 0.168, "UDACA/gpt2-204M-PubMedAbs"),
    ("204M-1.31B", "Mix", 0.195, "UDACA/gpt2-204M-USPTOandPubMedAbs"),
    ("345M-2.2B", "USPTO", 0.158, "UDACA/gpt2-345M-2.2B-USPTO"),
    ("345M-2.2B", "PubMed", 0.168, "UDACA/gpt2-345M-2.2B-PubMedAbs"),
    ("345M-2.2B", "Mix", 0.195, "UDACA/gpt2-345M-2.2B-USPTOandPubMedAbs"),
    ("810M-2B", "PubMed", 0.168, "UDACA/gpt2-810M-PubMedAbs"),
    ("810M-2B", "Mix", 0.195, "UDACA/gpt2-810M-2.2B-USPTOAndPubMedAbs"),
    ("1.5B-180M", "USPTO", 0.158, "UDACA/gpt2-1.5B-180M-USPTO"),
    ("1.5B-180M", "PubMed", 0.168, "UDACA/gpt2-1.5B-180M-PubMedAbs"),
    ("1.5B-180M", "Mix", 0.195, "UDACA/gpt2-1.5B-180M-USPTOAndPubMedAbs"),
]


def format_mmlu_doc(ex: dict) -> str:
    choices = ex["choices"]
    labels = ["A", "B", "C", "D"]
    opts = "\n".join(f"{l}. {c}" for l, c in zip(labels, choices))
    return f"Question: {ex['question']}\n{opts}\nAnswer: {labels[ex['answer']]}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--per_slice", type=int, default=250)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("cais/mmlu", "all", split="test")
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Build balanced 4-domain slices
    rng = np.random.default_rng(42)
    slice_inputs = {}
    for sname, subjects in SLICES.items():
        rows = [row for row in ds if row["subject"] in subjects]
        idx = rng.choice(len(rows), size=min(args.per_slice, len(rows)), replace=False)
        texts = [format_mmlu_doc(rows[int(i)]) for i in idx]
        enc = tok(texts, padding="max_length", max_length=256, truncation=True, return_tensors="pt")
        slice_inputs[sname] = (enc["input_ids"], enc["attention_mask"])
        print(f"[Slice {sname}] n_items={len(texts)} tokens={int(enc['attention_mask'].sum())}", flush=True)

    results = []
    weight_forensics = {}
    for family, cond, div, repo_id in MODELS:
        model = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=torch.float16).to(device)
        model.eval()
        # Lightweight forensic fingerprint for corrupt-eval check models & their collisions
        if repo_id in (
            "UDACA/gpt2-204M-USPTO", "UDACA/gpt2-204M-USPTOandPubMedAbs",
            "UDACA/gpt2-117M-2.2B-USPTO", "UDACA/gpt2-810M-2.2B-USPTOAndPubMedAbs",
        ):
            n_params = sum(p.numel() for p in model.parameters())
            wte = model.transformer.wte.weight.detach().float().cpu().numpy()
            has_nan = bool(np.isnan(wte).any() or np.isinf(wte).any())
            w_hash = hashlib.sha256(wte[:100, :64].tobytes()).hexdigest()[:16]
            weight_forensics[repo_id] = {"n_params": int(n_params), "wte_nan_inf": has_nan, "wte_sha256_prefix": w_hash}

        row = {"family": family, "cond": cond, "div_coeff": div, "repo_id": repo_id}
        slice_means = []
        for sname, (ids, attn) in slice_inputs.items():
            item_ces = []
            with torch.no_grad():
                for start in range(0, len(ids), 16):
                    bi = ids[start : start + 16].to(device)
                    ba = attn[start : start + 16].to(device)
                    logits = model(input_ids=bi, attention_mask=ba).logits.float()
                    shift_logits = logits[:, :-1, :]
                    shift_labels = bi[:, 1:]
                    shift_mask = ba[:, 1:].float()
                    tok_loss = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        reduction="none",
                    ).view_as(shift_labels)
                    per_item = (tok_loss * shift_mask).sum(dim=1) / torch.clamp(shift_mask.sum(dim=1), min=1.0)
                    item_ces.extend(per_item.cpu().tolist())
            ci = stats_ci.batch_scalar_ci(item_ces)
            row[f"{sname}_ce"] = ci["mean"]
            row[f"{sname}_ci_lo"] = ci["ci_t_low"]
            row[f"{sname}_ci_hi"] = ci["ci_t_high"]
            slice_means.append(ci["mean"])
        row["balanced_macro_ce"] = float(np.mean(slice_means))
        row["slice_std"] = float(np.std(slice_means, ddof=1))
        results.append(row)
        print(f"[A6 {family:10s} {cond:6s}] macroCE={row['balanced_macro_ce']:.4f} MED={row['MED_ce']:.3f} LAW={row['LAW_BUS_ce']:.3f} STEM={row['STEM_ce']:.3f}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Check how often Mix < PubMed and Mix < USPTO across complete triplets
    triplets = {}
    for r in results:
        triplets.setdefault(r["family"], {})[r["cond"]] = r
    mix_wins_macro = sum(1 for fam, d in triplets.items() if "Mix" in d and "USPTO" in d and "PubMed" in d and d["Mix"]["balanced_macro_ce"] < min(d["USPTO"]["balanced_macro_ce"], d["PubMed"]["balanced_macro_ce"]))
    pubmed_beats_uspto_med = sum(1 for fam, d in triplets.items() if "PubMed" in d and "USPTO" in d and d["PubMed"]["MED_ce"] < d["USPTO"]["MED_ce"])

    out = {
        "rows": results,
        "weight_forensics": weight_forensics,
        "mix_lowest_balanced_macro_ce_count": mix_wins_macro,
        "complete_triplet_count": sum(1 for d in triplets.values() if {"USPTO", "PubMed", "Mix"} <= set(d)),
        "pubmed_lower_med_ce_than_uspto_count": pubmed_beats_uspto_med,
        "paired_uspto_pubmed_count": sum(1 for d in triplets.values() if {"USPTO", "PubMed"} <= set(d)),
    }
    (args.out_dir / "a6_results.json").write_text(json.dumps(out, indent=2))
    print("Saved Exp A6:", {k: v for k, v in out.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
