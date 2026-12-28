"""Exp 16 offline analysis, summary JSON/CSVs, and publication-grade 3-panel figure.

Reads outputs/exp16_hess.json and outputs/exp16_lex.json (extracted from SNAP Exp 11, 14, 15 artifacts),
verifies algebraic identities, computes all correlations and paired t-tests, writes summary CSVs/JSON,
and renders plots/exp16_wte_dominance_and_exp15_inversion.{png,pdf}.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
OUT_DIR = THIS_DIR / "outputs"
PLOT_DIR = THIS_DIR / "plots"


def main() -> None:
    hess = json.loads((OUT_DIR / "exp16_hess.json").read_text())
    lex = json.loads((OUT_DIR / "exp16_lex.json").read_text())

    # 1. Exp 11 A2 real corpora + LB/UB
    e11 = hess["exp11_a2_seed42"]
    real_names = sorted(
        [k for k in e11 if k not in ("lb", "ub")],
        key=lambda k: e11[k]["full"]["mean"],
    )
    all_names = real_names + ["lb", "ub"]

    full_real = [e11[k]["full"]["mean"] for k in real_names]
    wte_xor_cnt_real = [e11[k]["support_stats"]["wte_xor_mean"] for k in real_names]
    closed_xor_real = [e11[k]["support_stats"]["closed_form_xor"] for k in real_names]
    blk_only_real = [e11[k]["blocks_only"]["mean"] for k in real_names]
    wte_pct_real = [e11[k]["additive_contrib"]["wte_pct"] for k in real_names]
    wte_xor_pct_real = [e11[k]["additive_contrib"]["wte_xor_pct"] for k in real_names]
    blk_pct_real = [e11[k]["additive_contrib"]["blocks_pct"] for k in real_names]

    r_xor, p_xor = stats.pearsonr(full_real, wte_xor_cnt_real)
    rho_xor, p_rho_xor = stats.spearmanr(full_real, wte_xor_cnt_real)
    r_cf, p_cf = stats.pearsonr(full_real, closed_xor_real)
    rho_cf, p_rho_cf = stats.spearmanr(full_real, closed_xor_real)
    f_xor_mae = float(np.mean(np.abs(np.array(full_real) - np.array(closed_xor_real))))
    f_xor_mre = float(np.mean(np.abs(np.array(full_real) - np.array(closed_xor_real)) / np.array(full_real)))
    r_blk, p_blk = stats.pearsonr(full_real, blk_only_real)
    rho_blk, p_rho_blk = stats.spearmanr(full_real, blk_only_real)

    # Write Exp 11 CSV
    with open(OUT_DIR / "exp11_a2_decomposition.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "corpus", "full_mean", "full_se", "wte_contrib", "wte_pct",
            "wte_xor_contrib", "wte_xor_pct", "wte_both_contrib", "wte_both_pct",
            "blocks_contrib", "blocks_pct", "wpe_contrib", "wte_only_mean",
            "blocks_only_mean", "blocks_only_se", "wte_active_per_batch",
            "wte_xor_mean", "closed_form_xor", "max_identity_err", "sha256_16",
        ])
        for k in all_names:
            d = e11[k]
            ac = d["additive_contrib"]
            ss = d["support_stats"]
            w.writerow([
                k, f"{d['full']['mean']:.6f}", f"{d['full']['se_jack']:.6f}",
                f"{ac['wte']:.6f}", f"{ac['wte_pct']:.2f}",
                f"{ac['wte_xor']:.6f}", f"{ac['wte_xor_pct']:.2f}",
                f"{ac['wte_both']:.6f}", f"{ac['wte_both_pct']:.2f}",
                f"{ac['blocks']:.6f}", f"{ac['blocks_pct']:.2f}", f"{ac['wpe']:.6f}",
                f"{d['wte_only']['mean']:.6f}",
                f"{d['blocks_only']['mean']:.6f}", f"{d['blocks_only']['se_jack']:.6f}",
                f"{ss['wte_active_per_batch']:.1f}", f"{ss['wte_xor_mean']:.1f}",
                f"{ss['closed_form_xor']:.6f}", f"{d['max_identity_err']:.2e}", d["sha256_16"],
            ])

    # 2. Exp 15 decomposition across screen & confirm
    e15_summary = {}
    with open(OUT_DIR / "exp15_decomposition.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "phase", "pair", "full_low", "full_high", "full_gap",
            "wte_contrib_low", "wte_contrib_high", "wte_contrib_gap", "wte_share_of_gap_pct",
            "wte_xor_gap", "wte_both_gap",
            "blk_contrib_low", "blk_contrib_high", "blk_contrib_gap",
            "blk_only_low", "blk_only_high", "blk_only_gap", "blk_only_gap_se",
            "lex_xor_low", "lex_xor_high", "lex_xor_gap",
            "d1_low", "d1_high", "d2_low", "d2_high",
        ])
        for phase in ["screen", "confirm"]:
            full_gaps, wte_gaps, wte_xor_gaps, wte_pct_of_gaps, wte_xor_pct_of_gaps = [], [], [], [], []
            blk_c_gaps, blk_o_gaps, lex_xor_gaps = [], [], []
            for j in range(6):
                dl = hess["exp15"][phase][f"low{j}"]
                dh = hess["exp15"][phase][f"high{j}"]
                ll = lex["exp15_cache_128tok"][phase][f"low{j}"]
                lh = lex["exp15_cache_128tok"][phase][f"high{j}"]
                fg = dh["full"]["mean"] - dl["full"]["mean"]
                wg = dh["additive_contrib"]["wte"] - dl["additive_contrib"]["wte"]
                wxg = dh["additive_contrib"]["wte_xor"] - dl["additive_contrib"]["wte_xor"]
                wbg = dh["additive_contrib"]["wte_both"] - dl["additive_contrib"]["wte_both"]
                bcg = dh["additive_contrib"]["blocks"] - dl["additive_contrib"]["blocks"]
                bog = dh["blocks_only"]["mean"] - dl["blocks_only"]["mean"]
                bog_se = math.sqrt(dh["blocks_only"]["se_jack"] ** 2 + dl["blocks_only"]["se_jack"] ** 2)
                lxg = lh["lex_xor_mean"] - ll["lex_xor_mean"]
                pct_gap = 100.0 * wg / fg
                pct_xor_gap = 100.0 * wxg / fg

                full_gaps.append(fg)
                wte_gaps.append(wg)
                wte_xor_gaps.append(wxg)
                wte_pct_of_gaps.append(pct_gap)
                wte_xor_pct_of_gaps.append(pct_xor_gap)
                blk_c_gaps.append(bcg)
                blk_o_gaps.append(bog)
                lex_xor_gaps.append(lxg)

                w.writerow([
                    phase, j, f"{dl['full']['mean']:.6f}", f"{dh['full']['mean']:.6f}", f"{fg:+.6f}",
                    f"{dl['additive_contrib']['wte']:.6f}", f"{dh['additive_contrib']['wte']:.6f}",
                    f"{wg:+.6f}", f"{pct_gap:.2f}", f"{wxg:+.6f}", f"{wbg:+.6f}",
                    f"{dl['additive_contrib']['blocks']:.6f}", f"{dh['additive_contrib']['blocks']:.6f}", f"{bcg:+.6f}",
                    f"{dl['blocks_only']['mean']:.6f}", f"{dh['blocks_only']['mean']:.6f}",
                    f"{bog:+.6f}", f"{bog_se:.6f}",
                    f"{ll['lex_xor_mean']:.1f}", f"{lh['lex_xor_mean']:.1f}", f"{lxg:+.1f}",
                    f"{ll['distinct_1']:.4f}", f"{lh['distinct_1']:.4f}",
                    f"{ll['distinct_2']:.4f}", f"{lh['distinct_2']:.4f}",
                ])
            t_bc, p_bc = stats.ttest_1samp(blk_c_gaps, 0.0)
            t_b, p_b = stats.ttest_1samp(blk_o_gaps, 0.0)
            t_f, p_f = stats.ttest_1samp(full_gaps, 0.0)
            r_diff6, p_diff6 = stats.pearsonr(lex_xor_gaps, full_gaps)
            arms12 = [f"{k}{j}" for j in range(6) for k in ("low", "high")]
            y_t2v = [hess["exp15"][phase][a]["full"]["mean"] for a in arms12]
            x_lex = [lex["exp15_cache_128tok"][phase][a]["lex_xor_mean"] for a in arms12]
            r_12, p_12 = stats.pearsonr(x_lex, y_t2v)
            e15_summary[phase] = {
                "full_gap_mean": float(np.mean(full_gaps)),
                "full_gap_range": [float(min(full_gaps)), float(max(full_gaps))],
                "full_gap_t5": float(t_f),
                "full_gap_p": float(p_f),
                "wte_share_of_gap_pct_range": [float(min(wte_pct_of_gaps)), float(max(wte_pct_of_gaps))],
                "wte_share_of_gap_pct_mean": float(np.mean(wte_pct_of_gaps)),
                "wte_xor_share_of_gap_pct_range": [float(min(wte_xor_pct_of_gaps)), float(max(wte_xor_pct_of_gaps))],
                "wte_xor_share_of_gap_pct_mean": float(np.mean(wte_xor_pct_of_gaps)),
                "blk_contrib_gap_mean": float(np.mean(blk_c_gaps)),
                "blk_contrib_gap_t5": float(t_bc),
                "blk_contrib_gap_p": float(p_bc),
                "blk_only_gap_mean": float(np.mean(blk_o_gaps)),
                "blk_only_gap_sd": float(np.std(blk_o_gaps, ddof=1)),
                "blk_only_gap_pos_count": int(sum(x > 0 for x in blk_o_gaps)),
                "blk_only_gap_t5": float(t_b),
                "blk_only_gap_p": float(p_b),
                "lex_xor_gap_mean": float(np.mean(lex_xor_gaps)),
                "r_lex_xor_vs_full_12arms": float(r_12),
                "p_lex_xor_vs_full_12arms": float(p_12),
                "r_lex_xor_gap_vs_full_gap_6pairs": float(r_diff6),
                "p_lex_xor_gap_vs_full_gap_6pairs": float(p_diff6),
            }

    # 3. Exp 14 A1 decomposition + lexical XOR
    e14_arms = ["low1", "high0", "sweep_p050", "high1", "low0"]
    e14_t2v = [hess["exp14_a1_seed42"][a]["full"]["mean"] for a in e14_arms]
    e14_lex = [lex["exp14_cache_128tok"][a]["lex_xor_mean"] for a in e14_arms]
    e14_wte_xor = [hess["exp14_a1_seed42"][a]["support_stats"]["wte_xor_mean"] for a in e14_arms]
    r_e14_lex, p_e14_lex = stats.pearsonr(e14_lex, e14_t2v)
    r_e14_wx, p_e14_wx = stats.pearsonr(e14_wte_xor, e14_t2v)
    with open(OUT_DIR / "exp14_a1_decomposition.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "full_mean", "wte_pct", "blk_only_mean", "wte_xor_mean", "lex_xor_mean", "tot_vocab_128tok"])
        for a in e14_arms:
            dh = hess["exp14_a1_seed42"][a]
            dl = lex["exp14_cache_128tok"][a]
            w.writerow([
                a, f"{dh['full']['mean']:.6f}", f"{dh['additive_contrib']['wte_pct']:.2f}",
                f"{dh['blocks_only']['mean']:.6f}", f"{dh['support_stats']['wte_xor_mean']:.1f}",
                f"{dl['lex_xor_mean']:.1f}", dl["total_vocab"],
            ])

    # 4. Input-vs-Fisher overlap summary across all 12 Exp 15 confirm arms
    ov_pcts = [v["overlap_pct_of_fisher"] for v in lex["exp15_input_vs_fisher_overlap_confirm"].values()]

    # 5. Multi-seed stability summary (Exp 11 A2 seeds 42/43/44, N=15)
    ms_summary = {}
    for corp, sd_map in hess["exp11_a2_multiseed_n15"].items():
        ms_summary[corp] = {}
        for metric in ["full", "wte_only", "blocks_only"]:
            vals = [sd_map[s][metric]["mean"] for s in ("42", "43", "44")]
            ses = [sd_map[s][metric]["se_jack"] for s in ("42", "43", "44")]
            ms_summary[corp][metric] = {
                "values": vals,
                "seed_sd": float(np.std(vals, ddof=1)),
                "mean_jack_se": float(np.mean(ses)),
            }

    # Max algebraic identity error across all 48 runs
    all_errs = (
        [v["max_identity_err"] for v in e11.values()]
        + [v["max_identity_err"] for m in hess["exp11_a2_multiseed_n15"].values() for v in m.values()]
        + [v["max_identity_err"] for v in hess["exp14_a1_seed42"].values()]
        + [v["max_identity_err"] for ph in ("screen", "confirm") for v in hess["exp15"][ph].values()]
    )

    summary = {
        "n_hessian_runs_analyzed": len(all_errs),
        "max_algebraic_identity_err": float(max(all_errs)),
        "exp11_a2_real_11": {
            "wte_pct_range": [float(min(wte_pct_real)), float(max(wte_pct_real))],
            "wte_xor_pct_range": [float(min(wte_xor_pct_real)), float(max(wte_xor_pct_real))],
            "blocks_pct_range": [float(min(blk_pct_real)), float(max(blk_pct_real))],
            "r_full_vs_wte_xor_count": float(r_xor),
            "p_full_vs_wte_xor_count": float(p_xor),
            "rho_full_vs_wte_xor_count": float(rho_xor),
            "r_full_vs_closed_form_xor": float(r_cf),
            "p_full_vs_closed_form_xor": float(p_cf),
            "rho_full_vs_closed_form_xor": float(rho_cf),
            "closed_form_xor_mae": f_xor_mae,
            "closed_form_xor_mre": f_xor_mre,
            "r_full_vs_blocks_only": float(r_blk),
            "p_full_vs_blocks_only": float(p_blk),
            "rho_full_vs_blocks_only": float(rho_blk),
            "ub_full": e11["ub"]["full"]["mean"],
            "ub_wte_pct": e11["ub"]["additive_contrib"]["wte_pct"],
            "ub_blocks_only": e11["ub"]["blocks_only"]["mean"],
            "ub_blocks_only_se": e11["ub"]["blocks_only"]["se_jack"],
            "min_real_blocks_only": float(min(blk_only_real)),
            "max_real_blocks_only": float(max(blk_only_real)),
            "lb_full": e11["lb"]["full"]["mean"],
            "lb_blocks_pct": e11["lb"]["additive_contrib"]["blocks_pct"],
        },
        "exp11_multiseed_n15": ms_summary,
        "exp14_a1": {
            "r_lex_xor_vs_full_5arms": float(r_e14_lex),
            "p_lex_xor_vs_full_5arms": float(p_e14_lex),
            "r_wte_xor_vs_full_5arms": float(r_e14_wx),
            "p_wte_xor_vs_full_5arms": float(p_e14_wx),
        },
        "exp15_inversion": e15_summary,
        "exp15_input_overlap_pct_of_fisher_range": [float(min(ov_pcts)), float(max(ov_pcts))],
        "exp15_input_overlap_pct_of_fisher_mean": float(np.mean(ov_pcts)),
        "full_pool_svd_ttr": lex["full_pool_svd_ttr"],
    }
    (OUT_DIR / "exp16_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # 6. Render 3-panel publication figure
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1.05, 1.0]})

    # Panel A: Additive decomposition across 11 real corpora + LB/UB
    ax = axes[0]
    order_a = real_names + ["ub", "lb"]
    labels_a = {
        "uspto": "USPTO", "pubmed": "PubMed", "uspto_pubmed_mix": "USPTO+PubMed",
        "wikitext103": "WikiText-103", "fineweb_edu": "FineWeb-Edu", "c4": "C4",
        "the_pile": "The Pile", "dolma": "Dolma", "openwebtext": "OpenWebText",
        "fineweb": "FineWeb", "slimpajama": "SlimPajama", "ub": "UB (uniform)", "lb": "LB (1-tok)",
    }
    y_pos = np.arange(len(order_a))
    w_xor = np.array([e11[k]["additive_contrib"]["wte_xor"] for k in order_a])
    w_both = np.array([e11[k]["additive_contrib"]["wte_both"] + e11[k]["additive_contrib"]["wte_below_1e8"] for k in order_a])
    w_blk = np.array([e11[k]["additive_contrib"]["blocks"] + e11[k]["additive_contrib"]["wpe"] for k in order_a])

    ax.barh(y_pos, w_xor, color="#1f77b4", label="wte XOR (disjoint tokens)")
    ax.barh(y_pos, w_both, left=w_xor, color="#6baed6", label="wte shared + <=1e-8")
    ax.barh(y_pos, w_blk, left=w_xor + w_both, color="#d95f02", label="12 Transformer blocks + wpe")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels_a[k] for k in order_a])
    ax.set_xlabel("Additive contribution to GPT-2 Task2Vec")
    ax.set_title("(A) Exact Layer Anatomy (11 Corpora)\nwte = 94.9%–96.7% on real corpora")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, 0.46)
    ax.text(
        0.252, 2.75,
        f"11 real corpora vs.\nclosed-form XOR:\n$r = {r_cf:.4f}$\n$\\rho = {rho_cf:.4f}$",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#888888"),
    )

    # Panel B: BLOCKS_ONLY across 11 real corpora + UB (resolves UB pathology, shows Mix averaging trade-off)
    ax = axes[1]
    order_b = sorted(real_names + ["ub"], key=lambda k: e11[k]["blocks_only"]["mean"])
    y_b = np.arange(len(order_b))
    m_b = np.array([e11[k]["blocks_only"]["mean"] for k in order_b])
    ci_b = np.array([e11[k]["blocks_only"]["ci95"][1] - e11[k]["blocks_only"]["mean"] for k in order_b])
    colors_b = [
        "#c0392b" if k == "ub" else ("#2e8b57" if k == "uspto_pubmed_mix" else "#4c72b0")
        for k in order_b
    ]
    ax.barh(y_b, m_b, xerr=ci_b, color=colors_b, ecolor="#333333", capsize=2.5, height=0.72)
    ax.set_yticks(y_b)
    ax.set_yticklabels([labels_a[k] for k in order_b])
    ax.set_xlabel("Non-embedding Task2Vec (blocks only)")
    ax.set_title("(B) Excluding wte/wpe (83,712 Block Filters)\nUB drops below every real corpus")
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(0, 0.0185)
    ax.text(
        0.0102, 0.35,
        f"Real vs. full T2V:\n$r={r_blk:.3f}, \\rho={rho_blk:.3f}$\nUB = 0.00747 (lowest)",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#fff4f4", ec="#c0392b"),
    )

    # Panel C: Exp 15 confirmation gap decomposition (all 6 folds)
    ax = axes[2]
    folds = np.arange(6)
    g_full = [hess["exp15"]["confirm"][f"high{j}"]["full"]["mean"] - hess["exp15"]["confirm"][f"low{j}"]["full"]["mean"] for j in range(6)]
    g_wte = [hess["exp15"]["confirm"][f"high{j}"]["additive_contrib"]["wte"] - hess["exp15"]["confirm"][f"low{j}"]["additive_contrib"]["wte"] for j in range(6)]
    g_blk = [hess["exp15"]["confirm"][f"high{j}"]["additive_contrib"]["blocks"] - hess["exp15"]["confirm"][f"low{j}"]["additive_contrib"]["blocks"] for j in range(6)]
    w_bar = 0.27
    ax.bar(folds - w_bar, g_full, width=w_bar, color="#2c3e50", label="Full Task2Vec gap")
    ax.bar(folds, g_wte, width=w_bar, color="#1f77b4", label="wte contrib gap (98–111%)")
    ax.bar(folds + w_bar, g_blk, width=w_bar, color="#d95f02", label="Blocks contrib gap (5/6 > 0)")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(folds)
    ax.set_xticklabels([f"Pair {j}" for j in range(6)])
    ax.set_ylabel("HIGH − LOW gap (confirmation)")
    ax.set_title("(C) Topic- & Length-Matched Reversal (6/6)\nwte drives 98–111% (XOR alone: 81–91%)")
    ax.legend(loc="lower center", frameon=True, framealpha=0.95, ncol=1)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(-0.0132, 0.0022)

    plt.tight_layout()
    for ext in ("png", "pdf"):
        out_f = PLOT_DIR / f"exp16_wte_dominance_and_exp15_inversion.{ext}"
        fig.savefig(out_f, dpi=300, bbox_inches="tight")
        print(f"SAVED {out_f}")
    plt.close(fig)


if __name__ == "__main__":
    main()
