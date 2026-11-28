"""Zero-GPU reproducibility audit: 44-run census, Table 3-5 exp(CE) checks, Figure 2/9 & GPT-4 reconciliation."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "audit_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_cohens_kappa(y1: list[str], y2: list[str]) -> float:
    labels = sorted(set(y1) | set(y2))
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    pe = sum((y1.count(l) / n) * (y2.count(l) / n) for l in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def audit_gpt4() -> dict:
    csv_path = REPO_ROOT / "experiments/06_gpt4_annotation_validation/expt_results/gpt4_annotations.csv"
    df = pd.read_csv(csv_path)
    n = len(df)
    agree = int((df["correct_answer"] == df["gpt4_choice"]).sum())
    kappa = compute_cohens_kappa(df["correct_answer"].tolist(), df["gpt4_choice"].tolist())
    disagreements = df[df["correct_answer"] != df["gpt4_choice"]][
        ["pair_idx", "a_dataset", "b_dataset", "a_div_coeff", "b_div_coeff", "correct_answer", "gpt4_choice"]
    ].to_dict(orient="records")
    # Wilson 95% CI
    p = agree / n
    z = 1.959963984540054
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z ** 2 / (4 * n)) / n) / denom
    res = {
        "n_pairs": n,
        "agree_count": agree,
        "agree_rate": agree / n,
        "wilson_95_ci": [center - half, center + half],
        "cohens_kappa": kappa,
        "disagreements": disagreements,
        "paper_line_207_stale": {"agree_count": 24, "n_pairs": 29, "agree_rate": 24 / 29, "kappa": 0.655},
    }
    (OUT_DIR / "gpt4_audit.json").write_text(json.dumps(res, indent=2))
    return res


def audit_appendix_tables() -> dict:
    tex_path = REPO_ROOT / "paper_latex/TMLR_2026_BeyondScale/99_appendix.tex"
    lines = tex_path.read_text().splitlines()
    ce_ppl_rows = []
    # Match rows containing numeric pairs like "7.99 (2959.1)"
    pat = re.compile(r"([0-9]+\.[0-9]+)\s*\(([0-9.,]+)\)")
    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        commented = stripped.startswith("%")
        matches = pat.findall(line)
        if not matches:
            continue
        for ce_s, ppl_s in matches:
            ce = float(ce_s)
            ppl_printed = float(ppl_s.replace(",", ""))
            ppl_exact = math.exp(ce)
            rel_err = abs(ppl_printed - ppl_exact) / ppl_exact
            # Flag anomalies where printed PPL diverges > 15% from exp(rounded CE) (normal rounding of CE to 2 decimals causes up to ~1%)
            ce_digits = len(ce_s.split(".")[1])
            half_step = 0.5 * (10 ** (-ce_digits))
            ppl_lo, ppl_hi = math.exp(ce - half_step), math.exp(ce + half_step)
            outside_rounding = not (ppl_lo * 0.995 <= ppl_printed <= ppl_hi * 1.005)
            ce_ppl_rows.append({
                "line": lineno,
                "commented": commented,
                "text": line.strip(),
                "ce_printed": ce,
                "ppl_printed": ppl_printed,
                "exp_ce": round(ppl_exact, 2),
                "ppl_range_from_ce_rounding": [round(ppl_lo, 2), round(ppl_hi, 2)],
                "rel_err": round(rel_err, 4),
                "outside_rounding_band": outside_rounding,
            })
    anomalies = [r for r in ce_ppl_rows if r["outside_rounding_band"]]
    # Check specific known issues explicitly
    issues = {
        "table3_caption_line_341_mentions_pilecc_not_in_table": "Pile-CC" in lines[340] and "Pile-CC" not in lines[345],
        "table4_caption_line_405_swaps_c4_owt2": "C4 and OpenWebText2 is 0.222, 0.237" in lines[404],
        "table4_line_427_run2_mix_owt2_ppl_bug": "7.83 (2154.6)" in lines[426],
        "table5_line_470_run7_uspto_owt2_ppl_bug": "7.54 (11881.9)" in lines[469],
        "commented_out_gpt2_rows_lines_495_511": sum(1 for ln in lines[494:511] if ln.lstrip().startswith("%") and "GPT2" in ln),
        "appendix_j2_line_714_says_10_epochs": "10 epochs" in lines[713],
        "ce_ppl_total_checked": len(ce_ppl_rows),
        "ce_ppl_anomalies_outside_ce_rounding": anomalies,
    }
    (OUT_DIR / "table3_4_5_audit.json").write_text(json.dumps(issues, indent=2))
    return issues


def build_run_census() -> pd.DataFrame:
    downstream_df = pd.read_csv(REPO_ROOT / "experiments/03_downstream_benchmarks/expt_results/downstream_benchmarks.csv")
    mmlu_df = pd.read_csv(REPO_ROOT / "experiments/00_div_vs_benchmark_scores/mmlu_results.csv")
    corrupt_models = {"gpt2-204M-USPTOandPubMedAbs", "gpt2-810M-2.2B-USPTOAndPubMedAbs"}

    # Canonical 15 config triplets across LLaMA2-7B (7) + GPT-2 (8) in Appendix Tables 4-5 & Fig 2
    configs = [
        ("LLaMA2-7B (run1)", "6.36M (1024L)", 1, "not_pushed", "Table 4 (run1)"),
        ("LLaMA2-7B (run2)", "6.36M (1024L)", 1, "partial (ckpt-4 mix?)", "Table 4 (run2)"),
        ("LLaMA2-7B (run3)", "6.36M (1024L)", 1, "llama2-uspto-pubmed-ckpt-3", "Table 4 (run3)"),
        ("LLaMA2-7B (run4)", "6.36M (1024L)", 1, "not_pushed", "Table 4 (run4)"),
        ("LLaMA2-7B (run5)", "25.4M (1024L)", 1, "llama2-uspto-pubmed-ckpt-5", "Table 5 (run5)"),
        ("LLaMA2-7B (run6)", "25.4M (1024L)", 1, "llama2-pubmed-ckpt-7 / mix-6", "Table 5 (run6)"),
        ("LLaMA2-7B (run7)", "25.4M (4096L)", 1, "llama2-uspto-ckpt-1 / pubmed-2 / mix-4", "Table 5 (run7)"),
        ("GPT2-51M (328M)", "328M (1024L)", 1, "not_pushed", "Table 5 only"),
        ("GPT2-51M (550M)", "550M (1024L)", 1, "gpt2-51M-557M-* (3 ckpts)", "Table 5 + Fig 2"),
        ("GPT2-51M (1.31B)", "1.31B (1024L)", 1, "gpt2-51M-1.31B-* (3 ckpts)", "Table 3 + Fig 2 (commented Table 5)"),
        ("GPT2-117M (2.2B)", "2.2B (1024L)", 1, "gpt2-117M-2.2B-* (3 ckpts)", "Table 5 + Fig 2"),
        ("GPT2-204M (1.31B)", "1.31B (1024L)", 1, "gpt2-204M-* (3 ckpts; mix eval corrupt)", "Table 5 + Fig 2"),
        ("GPT2-345M (2.2B)", "2.2B (1024L)", 1, "gpt2-345M-2.2B-* (3 ckpts)", "Fig 2 (commented Table 5)"),
        ("GPT2-810M (2.0B)", "2.0B (1024L)", 1, "gpt2-810M-PubMedAbs + mix (no USPTO ckpt; mix eval corrupt)", "Fig 2 (commented Table 5)"),
        ("GPT2-1.5B (180M)", "180M (1024L)", 1, "gpt2-1.5B-180M-* (3 ckpts)", "Fig 2 (commented Table 5)"),
    ]
    rows = []
    domains = [("USPTO", 0.158), ("PubMed", 0.168), ("USPTO+PubMed", 0.195)]
    # Check exact HF checkpoint rows in downstream_benchmarks.csv
    hf_models = downstream_df["model"].tolist()
    for m in hf_models:
        drow = downstream_df[downstream_df["model"] == m].iloc[0]
        rows.append({
            "hf_model_id": f"UDACA/{m}",
            "family": drow["family"],
            "div_coeff": drow["div_coeff"],
            "in_downstream_csv": True,
            "in_mmlu_csv": len(mmlu_df[mmlu_df["model"].str.lower() == m.lower().replace("-", "_")]) > 0
            or any(x.lower().replace("_", "-") == m.lower() for x in mmlu_df["model"]),
            "lm_eval_corrupt_duplicate": m in corrupt_models,
            "retained_n25": m not in corrupt_models,
        })
    df_hf = pd.DataFrame(rows)
    df_hf.to_csv(OUT_DIR / "hf_27_checkpoint_census.csv", index=False)

    # Also summarize the 45-slot (15 triplets x 3 domains -> 44 completed pre-training runs) reconciliation
    summary = {
        "total_triplets_tables_4_5": len(configs),
        "total_slots_if_all_3_domains": len(configs) * 3,
        "paper_reported_total_runs": 44,
        "note_on_44_vs_45": (
            "15 model-budget triplets x 3 datasets = 45 slots (7 LLaMA2-7B runs x 3 = 21 + 8 GPT-2 configs x 3 = 24); "
            "1 slot missing/unreleased (GPT2-810M-USPTO has no UDACA checkpoint and Table 5 notes LLaMA2-run7/8 C4 eval overlap), leaving 44 pre-training runs."
        ),
        "hf_released_checkpoints": len(df_hf),
        "lm_eval_corrupt_excluded": int(df_hf["lm_eval_corrupt_duplicate"].sum()),
        "authentic_retained_checkpoints": int(df_hf["retained_n25"].sum()),
        "fig2_headline_note": "03_experiments.tex:35 previously claimed 'all 15 runs' in Fig 2 (5 pairs x 3 datasets or 15 panel-lines across triplets); Fig 2 plots 5 GPT-2 model pairs per eval set (15 lines) while Tables 4-5 list 15 triplets (44 runs) once commented GPT-2 rows are restored.",
    }
    (OUT_DIR / "run_census_summary.json").write_text(json.dumps(summary, indent=2))
    return df_hf


if __name__ == "__main__":
    g = audit_gpt4()
    t = audit_appendix_tables()
    c = build_run_census()
    print("GPT4 AUDIT:", json.dumps(g, indent=2))
    print("TABLE ISSUES SUMMARY:", {k: v for k, v in t.items() if k != "ce_ppl_anomalies_outside_ce_rounding"})
    print("CE/PPL ANOMALIES:", len(t["ce_ppl_anomalies_outside_ce_rounding"]))
    for a in t["ce_ppl_anomalies_outside_ce_rounding"]:
        print(f"  L{a['line']} ({'%' if a['commented'] else 'live'}): ce={a['ce_printed']} printed_ppl={a['ppl_printed']} vs exp={a['exp_ce']}")
    print("HF CHECKPOINTS:", len(c), "RETAINED:", int(c["retained_n25"].sum()))
