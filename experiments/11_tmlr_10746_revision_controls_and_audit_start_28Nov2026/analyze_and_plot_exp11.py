"""Analyze all Exp 11 outputs (A2, A3, A4, A5, A6) and generate CSV tables + publication-grade plots."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import stats_ci


CORPUS_DISPLAY = {
    "lb": "Ref. Lower (LB)",
    "uspto": "USPTO",
    "pubmed": "PubMed Abs.",
    "uspto_pubmed_mix": "USPTO+PubMed (50/50)",
    "wikitext103": "WikiText-103",
    "openwebtext": "OpenWebText",
    "c4": "C4",
    "the_pile": "The Pile",
    "slimpajama": "SlimPajama-6B",
    "fineweb": "FineWeb",
    "fineweb_edu": "FineWeb-Edu",
    "dolma": "Dolmino/Dolma",
    "ub": "Ref. Upper (UB)",
}


def analyze_a2(out_root: Path, analysis_dir: Path, plot_dirs: list[Path]) -> pd.DataFrame:
    a2_dir = out_root / "a2"
    rows = []
    dist_mats = {}
    for corpus, disp in CORPUS_DISPLAY.items():
        fpath = a2_dir / f"{corpus}_seed42.json"
        if not fpath.exists():
            continue
        d = json.loads(fpath.read_text())
        t = d["task2vec"]
        tm = d["timing_sec"]
        vm = d["vram_mb"]
        row = {
            "corpus": corpus,
            "display": disp,
            "n_batches": t["n_batches"],
            "t2v_mean": t["mean"],
            "t2v_se_jack": t["se_jack"],
            "t2v_ci_lo": t["ci_jack_low"],
            "t2v_ci_hi": t["ci_jack_high"],
            "t2v_boot_lo": t["ci_boot_low"],
            "t2v_boot_hi": t["ci_boot_high"],
            "t2v_pair_std": t["pair_std"],
            "sbert_batch_cos": d.get("sbert_batch_cos", {}).get("mean"),
            "sbert_vendi_pool": d.get("sbert_pooled1000_vendi"),
            "sbert_rke_pool": d.get("sbert_pooled1000_rke"),
            "sbert_doc_cos_pool": d.get("sbert_pooled1000_doc_cos"),
            "bge_batch_cos": d.get("bge_batch_cos", {}).get("mean"),
            "bge_vendi_pool": d.get("bge_pooled1000_vendi"),
            "bge_rke_pool": d.get("bge_pooled1000_rke"),
            "bge_doc_cos_pool": d.get("bge_pooled1000_doc_cos"),
            "gpt2_emb_batch_cos": d.get("gpt2_emb_batch_cos", {}).get("mean"),
            "gpt2_emb_vendi_pool": d.get("gpt2_emb_pooled_vendi"),
            "distinct_1": d.get("lexical", {}).get("distinct_1", {}).get("mean"),
            "distinct_2": d.get("lexical", {}).get("distinct_2", {}).get("mean"),
            "distinct_mean_1_4": d.get("lexical", {}).get("distinct_mean_1_4", {}).get("mean"),
            "unigram_entropy": d.get("lexical", {}).get("unigram_entropy", {}).get("mean"),
            "lda_entropy": d.get("lda", {}).get("lda_entropy"),
            "t2v_total_sec": tm.get("task2vec_total"),
            "t2v_head_ft_sec": tm.get("task2vec_head_ft"),
            "t2v_fim_sec": tm.get("task2vec_mc_fisher"),
            "sbert_sec": tm.get("sbert"),
            "bge_sec": tm.get("bge"),
            "distinct_sec": tm.get("distinct_n"),
            "lda_sec": tm.get("lda"),
            "t2v_vram_mb": vm.get("task2vec_peak"),
        }
        rows.append(row)
        dmat_path = a2_dir / f"{corpus}_seed42_t2v_dist.npy"
        if dmat_path.exists():
            dist_mats[corpus] = np.load(dmat_path)

    df = pd.DataFrame(rows)
    df.to_csv(analysis_dir / "a2_matched_baselines.csv", index=False)

    # Cross-metric correlations across real corpora (excluding synthetic lb/ub)
    real_df = df[~df["corpus"].isin(["lb", "ub"])].copy()
    metrics = [
        "sbert_vendi_pool", "sbert_rke_pool", "sbert_doc_cos_pool", "sbert_batch_cos",
        "bge_vendi_pool", "bge_rke_pool", "bge_doc_cos_pool", "bge_batch_cos",
        "gpt2_emb_vendi_pool", "gpt2_emb_batch_cos", "distinct_1", "distinct_2", "distinct_mean_1_4", "lda_entropy",
    ]
    corrs = {}
    for m in metrics:
        sub = real_df[["t2v_mean", m]].dropna()
        if len(sub) >= 4:
            pr, pp = stats.pearsonr(sub["t2v_mean"], sub[m])
            sr, sp = stats.spearmanr(sub["t2v_mean"], sub[m])
            kt, kp = stats.kendalltau(sub["t2v_mean"], sub[m])
            corrs[m] = {"n": int(len(sub)), "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp), "kendall_tau": float(kt), "kendall_p": float(kp)}

    # Mixture vs component diffs (USPTO+PubMed vs max(USPTO, PubMed))
    mix_diffs = {}
    if all(k in dist_mats for k in ("uspto_pubmed_mix", "uspto", "pubmed")):
        mix_diffs["mix_minus_uspto"] = stats_ci.two_sample_u_stat_diff(dist_mats["uspto_pubmed_mix"], dist_mats["uspto"])
        mix_diffs["mix_minus_pubmed"] = stats_ci.two_sample_u_stat_diff(dist_mats["uspto_pubmed_mix"], dist_mats["pubmed"])

    # Seed variance decomposition (seeds 42, 43, 44 on matched N=15 subset)
    seed_var = {}
    for c in ("pubmed", "c4", "fineweb_edu"):
        s_means = []
        jack_se = None
        for sd in (42, 43, 44):
            fp = a2_dir / f"{c}_seed{sd}.json"
            dp = a2_dir / f"{c}_seed{sd}_t2v_dist.npy"
            if fp.exists() and dp.exists():
                D_s = np.load(dp)[:15, :15]
                j = stats_ci.u_stat_jackknife(D_s)
                s_means.append(j["mean"])
                if sd == 42:
                    jack_se = j["se_jack"]
        if len(s_means) >= 2:
            seed_var[c] = {
                "seed_means_N15": s_means,
                "seed_std": float(np.std(s_means, ddof=1)),
                "batch_jackknife_se_N15": jack_se,
            }

    lb_diag_path = a2_dir / "lb_diagnostic.json"
    lb_diag = json.loads(lb_diag_path.read_text()) if lb_diag_path.exists() else {}

    summary = {"cross_metric_correlations_real": corrs, "mix_diffs": mix_diffs, "seed_variance": seed_var, "lb_diagnostic": lb_diag}
    (analysis_dir / "a2_summary.json").write_text(json.dumps(summary, indent=2))

    # Plot A2: Horizontal bar + 95% Jackknife CI across all corpora
    if len(df) > 0:
        plot_df = df.sort_values("t2v_mean", ascending=True)
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        colors = ["#888888" if c in ("lb", "ub") else ("#2b6cb0" if c in ("fineweb", "fineweb_edu", "dolma", "slimpajama") else ("#d97706" if c == "uspto_pubmed_mix" else "#1f77b4")) for c in plot_df["corpus"]]
        y_pos = np.arange(len(plot_df))
        xerr_lo = plot_df["t2v_mean"] - plot_df["t2v_ci_lo"]
        xerr_hi = plot_df["t2v_ci_hi"] - plot_df["t2v_mean"]
        ax.barh(y_pos, plot_df["t2v_mean"], xerr=[xerr_lo, xerr_hi], color=colors, capsize=3, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(plot_df["display"], fontsize=9)
        ax.set_xlabel("Task2Vec Diversity Coefficient (95% Batch-Jackknife CI)", fontsize=10)
        ax.set_title("Disjoint-Batch Task2Vec Diversity Across Corpora", fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        for pd_dir in plot_dirs:
            fig.savefig(pd_dir / "exp11_a2_corpora_ci.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return df


def analyze_a3(out_root: Path, analysis_dir: Path, plot_dirs: list[Path]) -> dict:
    a3_dir = out_root / "a3"
    merged_conds = {}
    for fn in ("a3_part1.json", "a3_part2.json", "a3_results.json"):
        fp = a3_dir / fn
        if fp.exists():
            merged_conds.update(json.loads(fp.read_text()).get("conditions", {}))
    dist_mats = {k: np.load(a3_dir / f"a3_{k}_dist.npy") for k in merged_conds if (a3_dir / f"a3_{k}_dist.npy").exists()}
    contrasts = {}
    if "uniform_interleaved" in dist_mats:
        for k in merged_conds:
            if k != "uniform_interleaved" and k in dist_mats:
                contrasts[f"{k}_minus_uniform"] = stats_ci.two_sample_u_stat_diff(dist_mats[k], dist_mats["uniform_interleaved"])
    out = {"conditions": merged_conds, "contrasts": contrasts}
    (analysis_dir / "a3_merged.json").write_text(json.dumps(out, indent=2))

    if merged_conds:
        order = [k for k in ("uniform_interleaved", "source_homogeneous", "length_sorted", "semantic_clustered") if k in merged_conds]
        labels_map = {"uniform_interleaved": "Uniform Shuffled\n(50/50 batches)", "source_homogeneous": "Source-Homogeneous\n(Pure USPTO / PubMed)", "length_sorted": "Length-Sorted\nBatches", "semantic_clustered": "Semantic-Clustered\n(SBERT PC1)"}
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        means = [merged_conds[k]["mean"] for k in order]
        lo = [merged_conds[k]["mean"] - merged_conds[k]["ci_jack_low"] for k in order]
        hi = [merged_conds[k]["ci_jack_high"] - merged_conds[k]["mean"] for k in order]
        x = np.arange(len(order))
        ax.bar(x, means, yerr=[lo, hi], capsize=4, color=["#2b6cb0", "#d97706", "#38a169", "#805ad5"][:len(order)], width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels([labels_map.get(k, k) for k in order], fontsize=9)
        ax.set_ylabel("Task2Vec Diversity Coefficient\n(95% Jackknife CI)", fontsize=9.5)
        ax.set_title("Same-Data Batch-Construction Sensitivity\n(Fixed 10,240 USPTO+PubMed Docs)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        for pd_dir in plot_dirs:
            fig.savefig(pd_dir / "exp11_a3_batching_control.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    return out


def _a4_trends(rows: list[dict]) -> dict:
    trends = {}
    for sw in ("variety", "duplication", "disparity", "balance"):
        sub = sorted([r for r in rows if r["sweep"] == sw], key=lambda x: x["param"])
        if len(sub) >= 3:
            xs = [r["param"] for r in sub]
            ys = [r["task2vec"]["mean"] for r in sub]
            pr, pp = stats.pearsonr(xs, ys)
            sr, sp = stats.spearmanr(xs, ys)
            kt, kp = stats.kendalltau(xs, ys)
            trends[sw] = {"n": len(sub), "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp), "kendall_tau": float(kt), "kendall_p": float(kp)}
    return trends


def analyze_a4(out_root: Path, analysis_dir: Path, plot_dirs: list[Path]) -> dict:
    a4_dir = out_root / "a4"
    iid_rows, doc_rows = [], []
    for fn in ("a4_part1.json", "a4_part2.json", "a4_results.json"):
        fp = a4_dir / fn
        if fp.exists():
            iid_rows.extend(json.loads(fp.read_text()).get("rows", []))
    for fn in ("a4_doc_part1.json", "a4_doc_part2.json"):
        fp = a4_dir / fn
        if fp.exists():
            doc_rows.extend(json.loads(fp.read_text()).get("rows", []))

    iid_trends = _a4_trends(iid_rows)
    doc_trends = _a4_trends(doc_rows)
    primary_rows = doc_rows if doc_rows else iid_rows
    out = {
        "rows": primary_rows,
        "trends": doc_trends if doc_rows else iid_trends,
        "iid_seq": {"rows": iid_rows, "trends": iid_trends},
        "doc_grouped": {"rows": doc_rows, "trends": doc_trends},
    }
    (analysis_dir / "a4_merged.json").write_text(json.dumps(out, indent=2))

    if primary_rows:
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
        # Panel 1: Variety vs Exact Duplication (matched K)
        ax = axes[0]
        for sw, lbl, col, mk in [("variety", "Distinct concepts (K)", "#2b6cb0", "o"), ("duplication", "Exact copies of 1 concept", "#c53030", "s")]:
            sub = sorted([r for r in primary_rows if r["sweep"] == sw], key=lambda x: x["param"])
            if sub:
                xs = [r["param"] for r in sub]
                ys = [r["task2vec"]["mean"] for r in sub]
                elo = [r["task2vec"]["mean"] - r["task2vec"]["ci_jack_low"] for r in sub]
                ehi = [r["task2vec"]["ci_jack_high"] - r["task2vec"]["mean"] for r in sub]
                ax.errorbar(xs, ys, yerr=[elo, ehi], marker=mk, capsize=3, label=lbl, color=col, linewidth=2)
        if doc_rows and iid_rows:
            sub_iid = sorted([r for r in iid_rows if r["sweep"] == "variety"], key=lambda x: x["param"])
            if sub_iid:
                ax.plot([r["param"] for r in sub_iid], [r["task2vec"]["mean"] for r in sub_iid], linestyle="--", marker="x", color="#718096", label="Distinct (i.i.d. seqs)")
        ax.set_xlabel("Number of HMM components K")
        ax.set_ylabel("Task2Vec Diversity Coeff.")
        ax.set_title("Variety vs. Exact Duplication")
        ax.set_ylim(0.024, 0.072)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.4)

        # Panel 2: Disparity eps
        ax = axes[1]
        sub = sorted([r for r in primary_rows if r["sweep"] == "disparity"], key=lambda x: x["param"])
        if sub:
            xs = [r["param"] for r in sub]
            ys = [r["task2vec"]["mean"] for r in sub]
            elo = [r["task2vec"]["mean"] - r["task2vec"]["ci_jack_low"] for r in sub]
            ehi = [r["task2vec"]["ci_jack_high"] - r["task2vec"]["mean"] for r in sub]
            ax.errorbar(xs, ys, yerr=[elo, ehi], marker="^", capsize=3, color="#2f855a", linewidth=2)
        ax.set_xlabel("Transition-matrix disparity ε")
        ax.set_title("Disparity Sweep (K=5)")
        ax.grid(True, linestyle="--", alpha=0.4)

        # Panel 3: Balance skew p
        ax = axes[2]
        sub = sorted([r for r in primary_rows if r["sweep"] == "balance"], key=lambda x: x["param"])
        if sub:
            xs = [r["param"] for r in sub]
            ys = [r["task2vec"]["mean"] for r in sub]
            elo = [r["task2vec"]["mean"] - r["task2vec"]["ci_jack_low"] for r in sub]
            ehi = [r["task2vec"]["ci_jack_high"] - r["task2vec"]["mean"] for r in sub]
            ax.errorbar(xs, ys, yerr=[elo, ehi], marker="d", capsize=3, color="#805ad5", linewidth=2)
        ax.set_xlabel("Dominant concept weight p (K=2)")
        ax.set_title("Balance Skew Sweep")
        ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        for pd_dir in plot_dirs:
            fig.savefig(pd_dir / "exp11_a4_ginc_controls.png", dpi=200)
        plt.close(fig)
    return out


def analyze_a5(out_root: Path, analysis_dir: Path, plot_dirs: list[Path]) -> dict:
    a5_dir = out_root / "a5"
    a2_dir = out_root / "a2"
    probes = {}
    a5_corpora = ["lb", "ub", "uspto", "pubmed", "uspto_pubmed_mix", "wikitext103", "openwebtext", "c4", "fineweb", "fineweb_edu"]
    real_corpora = [c for c in a5_corpora if c not in ("lb", "ub")]

    gpt2_matched = {}
    for c in a5_corpora:
        dp = a2_dir / f"{c}_seed42_t2v_dist.npy"
        if dp.exists():
            D = np.load(dp)[:15, :15]
            gpt2_matched[c] = stats_ci.summarize_distance_matrix(D, name=c, seed=42)
    if gpt2_matched:
        probes["gpt2"] = gpt2_matched

    # Merge any JSON outputs (full or sharded) AND fallback directly to per-corpus .npy distance matrices
    for fn in sorted(a5_dir.glob("a5_*.json")):
        if "summary" in fn.name:
            continue
        d = json.loads(fn.read_text())
        probes.setdefault(d["probe_id"], {}).update(d["corpora"])

    probe_tags = {
        "EleutherAI/pythia-160m": "pythia-160m",
        "Qwen/Qwen2.5-0.5B": "qwen2_5-0_5b",
    }
    for pid, tag in probe_tags.items():
        for c in a5_corpora:
            npy_p = a5_dir / f"{tag}_{c}_dist.npy"
            if npy_p.exists() and c not in probes.get(pid, {}):
                D = np.load(npy_p)
                probes.setdefault(pid, {})[c] = stats_ci.summarize_distance_matrix(D, name=c, seed=42)

    corrs = {}
    pnames = list(probes.keys())
    for i in range(len(pnames)):
        for j in range(i + 1, len(pnames)):
            p1, p2 = pnames[i], pnames[j]
            common = [c for c in real_corpora if c in probes[p1] and c in probes[p2]]
            if len(common) >= 4:
                v1 = [probes[p1][c]["mean"] for c in common]
                v2 = [probes[p2][c]["mean"] for c in common]
                pr, pp = stats.pearsonr(v1, v2)
                sr, sp = stats.spearmanr(v1, v2)
                kt, kp = stats.kendalltau(v1, v2)
                corrs[f"{p1}__vs__{p2}"] = {"n": len(common), "corpora": common, "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp), "kendall_tau": float(kt), "kendall_p": float(kp)}
    out = {"probes": probes, "correlations": corrs}
    (analysis_dir / "a5_merged.json").write_text(json.dumps(out, indent=2))

    if len(probes) >= 2:
        order = [c for c in real_corpora if any(c in probes[p] for p in pnames)]
        if order:
            fig, ax = plt.subplots(figsize=(9.0, 4.2))
            x = np.arange(len(order))
            width = 0.26
            offsets = np.linspace(-width, width, len(pnames))
            colors = ["#1f77b4", "#2f855a", "#d97706"]
            for idx, pname in enumerate(pnames):
                ys = [probes[pname].get(c, {}).get("mean", np.nan) for c in order]
                ax.bar(x + offsets[idx], ys, width=width * 0.9, label=pname.split("/")[-1], color=colors[idx % len(colors)], alpha=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels([CORPUS_DISPLAY.get(c, c) for c in order], rotation=25, ha="right", fontsize=9)
            ax.set_ylabel("Task2Vec Diversity Coeff. (N=15)")
            ax.set_title("Cross-Probe Sensitivity Across Matched Corpora", fontweight="bold")
            ax.legend(fontsize=9)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            for pd_dir in plot_dirs:
                fig.savefig(pd_dir / "exp11_a5_probes.png", dpi=200)
            plt.close(fig)
    return out


def analyze_a6(out_root: Path, analysis_dir: Path) -> dict:
    a6_path = out_root / "a6" / "a6_results.json"
    if not a6_path.exists():
        return {}
    d = json.loads(a6_path.read_text())
    df = pd.DataFrame(d["rows"])
    df.to_csv(analysis_dir / "a6_mmlu_slices.csv", index=False)
    (analysis_dir / "a6_merged.json").write_text(json.dumps(d, indent=2))
    return d


def main():
    exp_dir = THIS_DIR
    out_root = exp_dir / "outputs"
    analysis_dir = exp_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plot_dirs = [exp_dir / "plots", exp_dir.parents[1] / "paper_latex/TMLR_2026_BeyondScale/plots", exp_dir.parents[1] / "paper_latex/DMLR_2026_BeyondScale/plots"]
    for pd_dir in plot_dirs:
        pd_dir.mkdir(parents=True, exist_ok=True)

    df_a2 = analyze_a2(out_root, analysis_dir, plot_dirs)
    a3 = analyze_a3(out_root, analysis_dir, plot_dirs)
    a4 = analyze_a4(out_root, analysis_dir, plot_dirs)
    a5 = analyze_a5(out_root, analysis_dir, plot_dirs)
    a6 = analyze_a6(out_root, analysis_dir)
    print(f"Analysis complete: A2={len(df_a2)} rows, A3={len(a3.get('conditions', {}))} conds, A4={len(a4.get('rows', []))} rows, A5={len(a5.get('probes', {}))} probes, A6={len(a6.get('rows', []))} models")


if __name__ == "__main__":
    main()
