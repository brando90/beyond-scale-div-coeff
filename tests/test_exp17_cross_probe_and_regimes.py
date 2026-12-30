"""Deterministic verification tests for Experiment 17 (cross-probe/untied anatomy, 0-epoch ablation, and zero-XOR/cross-domain Fisher regimes)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_REPO_EXP17 = REPO / "experiments" / "17_cross_probe_head_ablation_and_non_lexical_fisher_regimes_start_29Dec2026"
EXP17_DIR = _REPO_EXP17 if _REPO_EXP17.exists() else (REPO / "cross_probe_ablation_and_regimes")
EXP17_OUT = EXP17_DIR / "outputs"
sys.path.insert(0, str(EXP17_DIR))

import analyze_and_plot_exp17 as a17
import run_exp17_gpu as r17


def test_exp17_statistical_primitives_and_exact_20c10_permutation():
    """Verify exact (20 choose 10) quadratic vectorization against brute-force subset sums, Holm-Bonferroni, and ICC(A,1)."""
    rng = np.random.default_rng(17)
    X = rng.normal(size=(20, 12))
    X[:10, 0] += 2.5  # inject true group separation between batches 0..9 and 10..19
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = 1.0 - X @ X.T
    np.fill_diagonal(D, 0.0)

    res = a17.exact_20_choose_10_cross_within_perm(D)
    assert res["n_total_partitions"] == 184756
    assert res["n_unordered_splits"] == 92378
    assert res["obs_cross_minus_within"] > 0.1
    assert 0.0 < res["p_exact_two_sided"] < 1e-3

    # Brute-force check on 250 random 10-10 splits to verify the quadratic identity 0.5*(tot +- z^T D z)
    for _ in range(250):
        perm = rng.permutation(20)
        A, B = perm[:10], perm[10:]
        bf_within = (D[np.ix_(A, A)].sum() + D[np.ix_(B, B)].sum()) / 180.0
        bf_cross = D[np.ix_(A, B)].sum() / 100.0
        z = np.full(20, -1.0)
        z[A] = 1.0
        tot = D.sum()
        q = float(z @ D @ z)
        q_within = 0.5 * (tot + q) / 180.0
        q_cross = 0.5 * (tot - q) / 200.0
        assert abs(bf_within - q_within) < 1e-13
        assert abs(bf_cross - q_cross) < 1e-13

    # Holm-Bonferroni step-down monotonicity check
    hb = a17.holm_bonferroni({"h1": 0.001, "h2": 0.012, "h3": 0.011, "h4": 0.20})
    assert np.isclose(hb["h1"], 0.004)
    assert np.isclose(hb["h3"], 0.033)
    assert np.isclose(hb["h2"], 0.033)  # enforces step-down monotonicity max(0.033, 2*0.012=0.024)
    assert np.isclose(hb["h4"], 0.20)

    # ICC(A,1) identity vs shifted bias check
    x = [0.16, 0.18, 0.22, 0.24, 0.25]
    assert np.isclose(a17.icc_a1(x, x), 1.0)
    assert a17.icc_a1(x, [v + 0.05 for v in x]) < 0.85  # absolute agreement penalizes constant bias


def test_exp17_generalized_partition_decomposer_with_zero_pos():
    """Verify decompose_hessian_with_matrices handles both RoPE (n_pos=0) and learned-pos (n_pos>0) probes to <1e-13."""
    rng = np.random.default_rng(99)
    for n_pos in (0, 16):
        part = {
            "emb_module": "embed_tokens",
            "pos_module": "wpe" if n_pos > 0 else None,
            "n_emb": 64,
            "n_pos": n_pos,
            "n_blk": 120,
            "total_filters": 64 + n_pos + 120,
            "emb_tied_to_head": False,
        }
        H = rng.exponential(scale=1e-3, size=(6, part["total_filters"])).astype(np.float32)
        H[:, :64] = 0.0
        pref_sets, full_sets = [], []
        for b in range(6):
            toks = set(range(b * 5, b * 5 + 12))
            for t in toks:
                H[b, t] = float(rng.uniform(1e-4, 1e-2))
            pref_sets.append(toks)
            full_sets.append(toks | {63})
        dec = r17.decompose_hessian_with_matrices(H, part, pref_sets, full_sets)
        assert dec["max_identity_err"] < 1e-13
        ac = dec["additive_contrib"]
        assert abs((ac["emb"] + ac["pos"] + ac["blocks"]) - dec["full"]["mean"]) < 1e-14
        assert abs((ac["emb_xor"] + ac["emb_both"] + ac["emb_below_1e8"]) - ac["emb"]) < 1e-14
        assert dec["input_overlap"]["max_non_input_prefix_active_rows"] == 0


def test_exp17_committed_outputs_and_preregistered_assertions():
    summary_path = EXP17_OUT / "exp17_summary.json"
    if not summary_path.exists():
        pytest.skip("Exp 17 GPU outputs not yet populated")

    summary = json.loads(summary_path.read_text())
    assert summary["n_run_records"] == 129
    assert summary["max_algebraic_identity_err"] < 1e-14

    verdicts = summary["primary_hypotheses"]["verdicts"]
    holm_p = summary["primary_hypotheses"]["holm_p"]
    assert verdicts == {
        "H17_A1": "NOT_CONFIRMED",
        "H17_A2": "NOT_CONFIRMED",
        "H17_B1": "CONFIRMED",
        "H17_B2": "NOT_CONFIRMED",
        "H17_C1": "NOT_CONFIRMED",
        "H17_C2": "CONFIRMED",
    }
    assert holm_p["H17_B1"] < 0.001
    assert holm_p["H17_C2"] < 0.001

    # 1. Untied probes must have strictly zero non-input-prefix active embedding rows
    dom = summary["arm_A_cross_probe"]["per_probe_dominance"]
    for untied_pr in ("gpt2_untied", "pythia160m"):
        assert dom[untied_pr]["max_non_input_prefix_active_rows"] == 0
    for tied_pr in ("gpt2", "qwen25_0p5b"):
        assert dom[tied_pr]["max_non_input_prefix_active_rows"] > 500

    # 2. H17-A1 & H17-A2 empirical findings: >75% on gpt2/pythia160m/qwen25_0p5b vs ~58% on gpt2_untied;
    #    BLOCKS_ONLY drops UB below all 8 real corpora on 3/4 probes but NOT on pythia160m
    assert dom["gpt2"]["emb_pct_mean"] > 94.0
    assert dom["pythia160m"]["emb_pct_mean"] > 90.0
    assert dom["qwen25_0p5b"]["emb_pct_mean"] > 75.0
    assert 50.0 < dom["gpt2_untied"]["emb_pct_mean"] < 65.0

    ub_blk = summary["arm_A_cross_probe"]["per_probe_ub_blocks"]
    for pr in ("gpt2", "gpt2_untied", "qwen25_0p5b"):
        assert ub_blk[pr]["ub_blocks_only"] < ub_blk[pr]["min_real_blocks_only"]
    assert ub_blk["pythia160m"]["ub_blocks_only"] > ub_blk["pythia160m"]["max_real_blocks_only"]

    # 3. H17-B1 & H17-B2: 0-epoch frozen-probe speedup >= 6.5x and r > 0.99 / rho >= 0.97 on full Task2Vec,
    #    contrasting with BLOCKS_ONLY 0ep-vs-5ep shift (rho < 0.85)
    arm_b = summary["arm_B_zero_epoch_ablation"]
    assert arm_b["gpt2_real11_median_speedup"] >= 6.5
    assert arm_b["gpt2_real11_full_0ep_vs_5ep"]["pearson_r"] > 0.995
    assert arm_b["gpt2_real11_full_0ep_vs_5ep"]["spearman_rho"] >= 0.97
    assert arm_b["gpt2_real11_blocks_0ep_vs_5ep"]["spearman_rho"] < 0.85
    assert arm_b["gpt2_ub_0ep_blocks_only"] < arm_b["gpt2_min_real11_0ep_blocks_only"]

    # 4. H17-C1: Zero-XOR GINC input & Fisher XOR == 0 across all 17 conditions and ~99.5% block share
    c1 = summary["arm_C1_ginc_zero_xor"]
    assert c1["max_input_full_xor_across_17"] == 0.0
    assert c1["max_fisher_emb_xor_across_17"] == 0.0
    assert all(v["blocks_pct"] > 99.0 for v in c1["per_condition"].values())

    # 5. H17-C2: Cross-domain BLOCKS_ONLY strictly exceeds both single domains (exact 20c10 p = 2/184756)
    c2 = summary["arm_C2_fixed_corpus_batching"]["exact_20c10_perm_blocks_only"]
    assert c2["cross_uspto_pubmed_mean"] > 2.5 * max(c2["within_uspto_mean"], c2["within_pubmed_mean"])
    assert c2["n_extreme_partitions"] == 2
    assert np.isclose(c2["p_exact_two_sided"], 2.0 / 184756.0)
