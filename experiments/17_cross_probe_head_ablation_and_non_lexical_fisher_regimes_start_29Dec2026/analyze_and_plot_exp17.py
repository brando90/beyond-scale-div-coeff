"""Pre-registered statistical analyzer and figure generator for Experiment 17.

Evaluates primary hypotheses H17-A1..H17-C2 under exact step-down Holm-Bonferroni FWER control
(alpha = 0.05 across M = 6 two-sided tests), exports CSV/JSON summaries, and renders Figure 10.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


REAL_11 = [
    "uspto",
    "pubmed",
    "uspto_pubmed_mix",
    "wikitext103",
    "fineweb_edu",
    "c4",
    "the_pile",
    "dolma",
    "openwebtext",
    "fineweb",
    "slimpajama",
]
REAL_8 = [
    "uspto",
    "pubmed",
    "uspto_pubmed_mix",
    "wikitext103",
    "fineweb_edu",
    "c4",
    "openwebtext",
    "fineweb",
]
PROBES_4 = ["gpt2", "gpt2_untied", "pythia160m", "qwen25_0p5b"]


def jackknife_u_from_mat(D: np.ndarray) -> dict:
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    tot = float(D.sum())
    mu = tot / (n * (n - 1))
    rs = D.sum(axis=1)
    loo = (tot - 2.0 * rs) / ((n - 1) * (n - 2))
    var_j = max(0.0, ((n - 1.0) / n) * float(np.sum((loo - loo.mean()) ** 2)))
    se = math.sqrt(var_j)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_stat = mu / se if se > 0 else float("inf")
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if se > 0 else 0.0
    return {
        "n": n,
        "mean": mu,
        "var_jack": var_j,
        "se_jack": se,
        "ci95": [mu - t_crit * se, mu + t_crit * se],
        "t_stat": t_stat,
        "p_two_sided": p_val,
    }


def welch_u_diff(D1: np.ndarray, D2: np.ndarray) -> dict:
    j1 = jackknife_u_from_mat(D1)
    j2 = jackknife_u_from_mat(D2)
    diff = j1["mean"] - j2["mean"]
    v1, v2 = j1["var_jack"], j2["var_jack"]
    se = math.sqrt(max(1e-30, v1 + v2))
    num = (v1 + v2) ** 2
    den = (v1 ** 2) / max(1, j1["n"] - 1) + (v2 ** 2) / max(1, j2["n"] - 1)
    df = num / max(1e-30, den)
    t_stat = diff / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    t_crit = float(stats.t.ppf(0.975, df=df))
    return {
        "diff": float(diff),
        "se": float(se),
        "df": float(df),
        "t_stat": float(t_stat),
        "p_two_sided": p_val,
        "ci95": [float(diff - t_crit * se), float(diff + t_crit * se)],
        "mean_1": j1["mean"],
        "mean_2": j2["mean"],
    }


def icc_a1(x: list[float], y: list[float]) -> float:
    Y = np.column_stack([np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)])
    n, k = Y.shape
    row_m = Y.mean(axis=1)
    col_m = Y.mean(axis=0)
    gm = float(Y.mean())
    ms_r = float(k * np.sum((row_m - gm) ** 2) / (n - 1))
    ms_c = float(n * np.sum((col_m - gm) ** 2) / (k - 1))
    ss_e = float(np.sum((Y - row_m[:, None] - col_m[None, :] + gm) ** 2))
    ms_e = ss_e / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + (k / float(n)) * (ms_c - ms_e)
    return float((ms_r - ms_e) / max(1e-30, denom))


def agreement_metrics(x_ref: list[float], y_alt: list[float], n_perm: int = 50000, seed: int = 42) -> dict:
    x = np.asarray(x_ref, dtype=np.float64)
    y = np.asarray(y_alt, dtype=np.float64)
    pr, pp = stats.pearsonr(x, y)
    sr, sp_asym = stats.spearmanr(x, y)
    kt, kp = stats.kendalltau(x, y)
    rng = np.random.default_rng(seed)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    obs_rho = float(stats.pearsonr(rx, ry)[0])
    rx_c = rx - rx.mean()
    denom_r = max(1e-30, float(np.linalg.norm(rx_c)) * float(np.linalg.norm(ry - ry.mean())))
    perms = np.vstack([rng.permutation(ry) for _ in range(n_perm)])
    rhos = ((perms - ry.mean()) @ rx_c) / denom_r
    cnt = int(np.sum(np.abs(rhos) >= abs(obs_rho) - 1e-12))
    sp_perm = float((cnt + 1) / (n_perm + 1))
    sp_cons = float(max(sp_asym, sp_perm))
    bias = float(np.mean(y - x))
    mae = float(np.mean(np.abs(y - x)))
    return {
        "n": int(len(x)),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p_t": float(sp_asym),
        "spearman_p_perm": sp_perm,
        "spearman_p_conservative": sp_cons,
        "kendall_tau": float(kt),
        "kendall_p": float(kp),
        "icc_a1": icc_a1(x.tolist(), y.tolist()),
        "mean_ref": float(np.mean(x)),
        "mean_alt": float(np.mean(y)),
        "mean_bias_alt_minus_ref": bias,
        "mae": mae,
    }


def exact_20_choose_10_cross_within_perm(D: np.ndarray) -> dict:
    """Exact enumeration over all (20 choose 10) = 184,756 partitions of 20 batches into 10 + 10."""
    D = np.asarray(D, dtype=np.float64)
    assert D.shape == (20, 20)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    total_sum = float(D.sum())  # 2 * sum_{i<j} D_ij over all 190 pairs

    # For any subset A of size 10 and B = complement of size 10:
    # S_AA = sum_{i in A, j in A} D_ij (90 off-diag entries), S_BB = sum_{i in B, j in B} D_ij (90 off-diag entries)
    # 2 * S_AB = total_sum - S_AA - S_BB (200 off-diag entries -> 100 cross pairs)
    # mean_within = (S_AA + S_BB) / 180.0
    # mean_cross  = (total_sum - S_AA - S_BB) / 200.0
    idx_all = np.arange(20)
    A0 = np.arange(10)
    B0 = np.arange(10, 20)
    s_aa0 = float(D[np.ix_(A0, A0)].sum())
    s_bb0 = float(D[np.ix_(B0, B0)].sum())
    within_uspto = s_aa0 / 90.0
    within_pubmed = s_bb0 / 90.0
    obs_within = (s_aa0 + s_bb0) / 180.0
    obs_cross = (total_sum - s_aa0 - s_bb0) / 200.0
    obs_diff = obs_cross - obs_within

    # Enumerate unique 92,378 unordered splits by fixing element 0 in A (choosing remaining 9 from 1..19)
    # Symmetry: (A, B) and (B, A) have identical T(A, B), so fraction over 92,378 == fraction over 184,756!
    combos_rest = np.array(list(itertools.combinations(range(1, 20), 9)), dtype=np.int64)  # (92378, 9)
    m = combos_rest.shape[0]
    A_mat = np.column_stack([np.zeros(m, dtype=np.int64), combos_rest])  # (92378, 10)
    mask_mat = np.zeros((m, 20), dtype=bool)
    rows_idx = np.arange(m)[:, None]
    mask_mat[rows_idx, A_mat] = True
    # Vectorized S_AA + S_BB using mask indicator z in {-1, +1}:
    # z_i z_j = +1 if same group, -1 if cross group!
    # Wait: sum_{i,j} z_i D_ij z_j = (S_AA + S_BB) - 2 * S_AB!
    # Since (S_AA + S_BB) + 2 * S_AB = total_sum, we have:
    # S_AA + S_BB = 0.5 * (total_sum + z^T D z) and 2 * S_AB = 0.5 * (total_sum - z^T D z)!
    Z = np.where(mask_mat, 1.0, -1.0)  # (92378, 20)
    quad = np.einsum("mi,ij,mj->m", Z, D, Z)
    s_within = 0.5 * (total_sum + quad)
    s_cross2 = 0.5 * (total_sum - quad)
    t_all = (s_cross2 / 200.0) - (s_within / 180.0)
    ge_cnt_unordered = int(np.sum(np.abs(t_all) >= abs(obs_diff) - 1e-15))
    p_exact = float(ge_cnt_unordered / float(m))
    return {
        "within_uspto_mean": within_uspto,
        "within_pubmed_mean": within_pubmed,
        "within_avg_mean": obs_within,
        "cross_uspto_pubmed_mean": obs_cross,
        "obs_cross_minus_within": obs_diff,
        "n_total_partitions": int(2 * m),
        "n_unordered_splits": int(m),
        "n_extreme_partitions": int(2 * ge_cnt_unordered),
        "p_exact_two_sided": p_exact,
    }


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank_idx, (k, p) in enumerate(items):
        val = min(1.0, p * float(m - rank_idx))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--plots_dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(args.runs_dir.glob("*.json"))
    records = [json.loads(f.read_text()) for f in all_files]
    max_id_err = max(r["max_identity_err"] for r in records)

    def get_pc(probe: str, corpus: str, ep: int, n: int) -> dict:
        p = args.runs_dir / f"{probe}__{corpus}__ep{ep}__n{n}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing required run record: {p}")
        return json.loads(p.read_text())

    # --- H17-A1: Cross-probe & untied token-embedding dominance (> 75% across 8 real corpora) ---
    a1_per_probe = {}
    for pr in PROBES_4:
        shares = [get_pc(pr, c, 5, 15)["additive_contrib"]["emb_pct"] for c in REAL_8]
        xor_shares = [get_pc(pr, c, 5, 15)["additive_contrib"]["emb_xor_pct"] for c in REAL_8]
        both_shares = [get_pc(pr, c, 5, 15)["additive_contrib"]["emb_both_pct"] for c in REAL_8]
        blk_shares = [get_pc(pr, c, 5, 15)["additive_contrib"]["blocks_pct"] for c in REAL_8]
        diffs = np.asarray(shares, dtype=np.float64) - 75.0
        m_sh = float(np.mean(shares))
        sd_sh = float(np.std(shares, ddof=1))
        se_sh = sd_sh / math.sqrt(len(shares))
        t_stat = float((m_sh - 75.0) / max(1e-30, se_sh))
        p_two = float(2.0 * stats.t.sf(abs(t_stat), df=len(shares) - 1))
        t_crit = float(stats.t.ppf(0.975, df=len(shares) - 1))

        # Closed-form XOR correlations across the 8 real corpora
        full_vals = [get_pc(pr, c, 5, 15)["full"]["mean"] for c in REAL_8]
        cf_arch = [get_pc(pr, c, 5, 15)["support_stats"]["closed_form_xor_arch"] for c in REAL_8]
        cf_act = [get_pc(pr, c, 5, 15)["support_stats"]["closed_form_xor_act"] for c in REAL_8]
        non_in_max = max(get_pc(pr, c, 5, 15)["input_overlap"]["max_non_input_prefix_active_rows"] for c in REAL_8)
        in_pct_mean = float(np.mean([get_pc(pr, c, 5, 15)["input_overlap"]["pct_fisher_in_input_prefix"] for c in REAL_8]))

        a1_per_probe[pr] = {
            "emb_pct_mean": m_sh,
            "emb_pct_ci95": [m_sh - t_crit * se_sh, m_sh + t_crit * se_sh],
            "emb_pct_range": [float(min(shares)), float(max(shares))],
            "emb_xor_pct_range": [float(min(xor_shares)), float(max(xor_shares))],
            "emb_both_pct_range": [float(min(both_shares)), float(max(both_shares))],
            "blocks_pct_range": [float(min(blk_shares)), float(max(blk_shares))],
            "t7_vs_75pct": t_stat,
            "p_two_sided_vs_75pct": p_two,
            "cf_arch_pearson_r": float(stats.pearsonr(full_vals, cf_arch)[0]),
            "cf_arch_spearman_rho": float(stats.spearmanr(full_vals, cf_arch)[0]),
            "cf_arch_mae": float(np.mean(np.abs(np.array(full_vals) - np.array(cf_arch)))),
            "cf_act_pearson_r": float(stats.pearsonr(full_vals, cf_act)[0]),
            "cf_act_spearman_rho": float(stats.spearmanr(full_vals, cf_act)[0]),
            "cf_act_mae": float(np.mean(np.abs(np.array(full_vals) - np.array(cf_act)))),
            "mean_pct_fisher_in_input_prefix": in_pct_mean,
            "max_non_input_prefix_active_rows": int(non_in_max),
            "mean_blk_both_active": float(np.mean([get_pc(pr, c, 5, 15)["support_stats"]["blk_both_active_mean"] for c in REAL_8])),
            "mean_emb_xor_count": float(np.mean([get_pc(pr, c, 5, 15)["support_stats"]["emb_xor_mean"] for c in REAL_8])),
        }

    non_ref_probes = ["gpt2_untied", "pythia160m", "qwen25_0p5b"]
    p_a1_raw = max(a1_per_probe[pr]["p_two_sided_vs_75pct"] for pr in non_ref_probes)

    # --- H17-A2: Cross-probe BLOCKS_ONLY uniform-noise rejection & rank agreement ---
    a2_per_probe = {}
    for pr in PROBES_4:
        ub_rec = get_pc(pr, "ub", 5, 15)
        real_recs = {c: get_pc(pr, c, 5, 15) for c in REAL_8}
        min_c = min(REAL_8, key=lambda c: real_recs[c]["blocks_only"]["mean"])
        max_c = max(REAL_8, key=lambda c: real_recs[c]["blocks_only"]["mean"])
        wtest = welch_u_diff(
            np.array(real_recs[min_c]["matrices"]["D_blk_only"]),
            np.array(ub_rec["matrices"]["D_blk_only"]),
        )
        a2_per_probe[pr] = {
            "ub_full": ub_rec["full"]["mean"],
            "ub_blocks_only": ub_rec["blocks_only"]["mean"],
            "ub_blocks_ci95": ub_rec["blocks_only"]["ci95"],
            "min_real_corpus": min_c,
            "min_real_blocks_only": real_recs[min_c]["blocks_only"]["mean"],
            "max_real_corpus": max_c,
            "max_real_blocks_only": real_recs[max_c]["blocks_only"]["mean"],
            "min_real_minus_ub": wtest,
        }
    p_a2_raw = max(a2_per_probe[pr]["min_real_minus_ub"]["p_two_sided"] for pr in PROBES_4)

    cross_probe_blk_corrs = {}
    for p1, p2 in [("gpt2", "pythia160m"), ("gpt2", "qwen25_0p5b"), ("pythia160m", "qwen25_0p5b"), ("gpt2", "gpt2_untied")]:
        v1 = [get_pc(p1, c, 5, 15)["blocks_only"]["mean"] for c in REAL_8]
        v2 = [get_pc(p2, c, 5, 15)["blocks_only"]["mean"] for c in REAL_8]
        cross_probe_blk_corrs[f"{p1}__vs__{p2}"] = agreement_metrics(v1, v2)

    # --- H17-B1 & H17-B2: 0-Epoch vs 5-Epoch across all 11 real corpora (+ LB, UB) on GPT-2 ---
    g5_full = [get_pc("gpt2", c, 5, 20)["full"]["mean"] for c in REAL_11]
    g0_full = [get_pc("gpt2", c, 0, 20)["full"]["mean"] for c in REAL_11]
    g5_blk = [get_pc("gpt2", c, 5, 20)["blocks_only"]["mean"] for c in REAL_11]
    g0_blk = [get_pc("gpt2", c, 0, 20)["blocks_only"]["mean"] for c in REAL_11]
    t5_sec = [get_pc("gpt2", c, 5, 20)["timing"]["total_sec"] for c in REAL_11]
    t0_sec = [get_pc("gpt2", c, 0, 20)["timing"]["total_sec"] for c in REAL_11]

    b1_agree = agreement_metrics(g5_full, g0_full)
    b2_agree = agreement_metrics(g5_blk, g0_blk)
    speedup_median = float(np.median(t5_sec) / max(1e-9, np.median(t0_sec)))
    speedup_per_corpus_median = float(np.median(np.array(t5_sec) / np.maximum(1e-9, np.array(t0_sec))))

    ub0_blk = get_pc("gpt2", "ub", 0, 15)["blocks_only"]["mean"]
    lb5_rec = get_pc("gpt2", "lb", 5, 15)
    lb0_rec = get_pc("gpt2", "lb", 0, 15)
    p_b1_raw = b1_agree["spearman_p_conservative"]
    p_b2_raw = b2_agree["spearman_p_conservative"]

    # Also compute 0-epoch vs 5-epoch across all 4 probes on REAL_8 (N=15)
    ep0_vs_ep5_by_probe = {}
    for pr in PROBES_4:
        f5 = [get_pc(pr, c, 5, 15)["full"]["mean"] for c in REAL_8]
        f0 = [get_pc(pr, c, 0, 15)["full"]["mean"] for c in REAL_8]
        bk5 = [get_pc(pr, c, 5, 15)["blocks_only"]["mean"] for c in REAL_8]
        bk0 = [get_pc(pr, c, 0, 15)["blocks_only"]["mean"] for c in REAL_8]
        s5 = [get_pc(pr, c, 5, 15)["timing"]["total_sec"] for c in REAL_8]
        s0 = [get_pc(pr, c, 0, 15)["timing"]["total_sec"] for c in REAL_8]
        ep0_vs_ep5_by_probe[pr] = {
            "full_agreement": agreement_metrics(f5, f0),
            "blocks_only_agreement": agreement_metrics(bk5, bk0),
            "median_sec_5ep": float(np.median(s5)),
            "median_sec_0ep": float(np.median(s0)),
            "median_speedup": float(np.median(s5) / max(1e-9, np.median(s0))),
            "ub_0ep_blocks_only": get_pc(pr, "ub", 0, 15)["blocks_only"]["mean"],
            "min_real_0ep_blocks_only": float(min(bk0)),
        }

    # --- H17-C1: Zero-XOR GINC grammar decomposition ---
    ginc_files = sorted(args.runs_dir.glob("ginc__*__ep5__n15.json"))
    ginc_recs = {json.loads(f.read_text())["label"]: json.loads(f.read_text()) for f in ginc_files}
    max_ginc_input_xor = max(r["input_overlap"]["input_full_xor_mean"] for r in ginc_recs.values())
    max_ginc_emb_xor = max(r["support_stats"]["emb_xor_mean"] for r in ginc_recs.values())
    c1_var_test = welch_u_diff(
        np.array(ginc_recs["variety_K10"]["matrices"]["D_blk_only"]),
        np.array(ginc_recs["variety_K1"]["matrices"]["D_blk_only"]),
    )
    c1_dup_test = welch_u_diff(
        np.array(ginc_recs["dup_K20"]["matrices"]["D_blk_only"]),
        np.array(ginc_recs["dup_K1"]["matrices"]["D_blk_only"]),
    )
    c1_disp_test = welch_u_diff(
        np.array(ginc_recs["disparity_eps1.0"]["matrices"]["D_blk_only"]),
        np.array(ginc_recs["disparity_eps0.0"]["matrices"]["D_blk_only"]),
    )
    p_c1_raw = c1_var_test["p_two_sided"]

    # --- H17-C2: Fixed-corpus batching & exact (20 choose 10) cross-domain BLOCKS_ONLY permutation test ---
    batch_conds = ["uniform_interleaved", "length_sorted", "source_homogeneous", "semantic_clustered"]
    batch_recs = {
        c: json.loads((args.runs_dir / f"batching__{c}__ep5__n20.json").read_text())
        for c in batch_conds
    }
    c2_perm_blk = exact_20_choose_10_cross_within_perm(np.array(batch_recs["source_homogeneous"]["matrices"]["D_blk_only"]))
    c2_perm_full = exact_20_choose_10_cross_within_perm(np.array(batch_recs["source_homogeneous"]["matrices"]["D_full"]))
    c2_sem_vs_uni_blk = welch_u_diff(
        np.array(batch_recs["semantic_clustered"]["matrices"]["D_blk_only"]),
        np.array(batch_recs["uniform_interleaved"]["matrices"]["D_blk_only"]),
    )
    p_c2_raw = c2_perm_blk["p_exact_two_sided"]

    # --- Holm-Bonferroni across all M = 6 primary tests ---
    raw_p = {
        "H17_A1": p_a1_raw,
        "H17_A2": p_a2_raw,
        "H17_B1": p_b1_raw,
        "H17_B2": p_b2_raw,
        "H17_C1": p_c1_raw,
        "H17_C2": p_c2_raw,
    }
    holm_p = holm_bonferroni(raw_p)

    verdicts = {
        "H17_A1": (
            "CONFIRMED"
            if (all(a1_per_probe[pr]["emb_pct_mean"] > 75.0 for pr in PROBES_4) and holm_p["H17_A1"] < 0.05)
            else "NOT_CONFIRMED"
        ),
        "H17_A2": (
            "CONFIRMED"
            if (
                all(a2_per_probe[pr]["min_real_minus_ub"]["diff"] > 0 for pr in PROBES_4)
                and holm_p["H17_A2"] < 0.05
                and min(
                    cross_probe_blk_corrs["gpt2__vs__pythia160m"]["spearman_rho"],
                    cross_probe_blk_corrs["gpt2__vs__qwen25_0p5b"]["spearman_rho"],
                    cross_probe_blk_corrs["pythia160m__vs__qwen25_0p5b"]["spearman_rho"],
                )
                > 0.60
            )
            else "NOT_CONFIRMED"
        ),
        "H17_B1": (
            "CONFIRMED"
            if (b1_agree["spearman_rho"] >= 0.95 and holm_p["H17_B1"] < 0.05 and speedup_median >= 3.5)
            else "NOT_CONFIRMED"
        ),
        "H17_B2": (
            "CONFIRMED"
            if (b2_agree["spearman_rho"] >= 0.85 and holm_p["H17_B2"] < 0.05 and ub0_blk < min(g0_blk))
            else "NOT_CONFIRMED"
        ),
        "H17_C1": (
            "CONFIRMED"
            if (
                max_ginc_input_xor == 0.0
                and c1_var_test["diff"] > 0.0
                and holm_p["H17_C1"] < 0.05
                and (c1_dup_test["ci95"][0] <= 0.0 <= c1_dup_test["ci95"][1])
            )
            else "NOT_CONFIRMED"
        ),
        "H17_C2": (
            "CONFIRMED"
            if (
                c2_perm_blk["obs_cross_minus_within"] > 0.0
                and c2_perm_blk["cross_uspto_pubmed_mean"]
                > max(c2_perm_blk["within_uspto_mean"], c2_perm_blk["within_pubmed_mean"])
                and batch_recs["semantic_clustered"]["blocks_only"]["mean"]
                > batch_recs["uniform_interleaved"]["blocks_only"]["mean"]
                and holm_p["H17_C2"] < 0.05
            )
            else "NOT_CONFIRMED"
        ),
    }

    # Explain GPT-2 vs Qwen2.5-0.5B scale ratio across REAL_8 empirically (Codex M6 closure)
    obs_ratios = [get_pc("gpt2", c, 5, 15)["full"]["mean"] / get_pc("qwen25_0p5b", c, 5, 15)["full"]["mean"] for c in REAL_8]
    cf_arch_ratios = [
        get_pc("gpt2", c, 5, 15)["support_stats"]["closed_form_xor_arch"]
        / get_pc("qwen25_0p5b", c, 5, 15)["support_stats"]["closed_form_xor_arch"]
        for c in REAL_8
    ]
    cf_act_ratios = [
        get_pc("gpt2", c, 5, 15)["support_stats"]["closed_form_xor_act"]
        / get_pc("qwen25_0p5b", c, 5, 15)["support_stats"]["closed_form_xor_act"]
        for c in REAL_8
    ]

    summary = {
        "n_run_records": len(records),
        "max_algebraic_identity_err": float(max_id_err),
        "primary_hypotheses": {
            "raw_p": raw_p,
            "holm_p": holm_p,
            "verdicts": verdicts,
        },
        "arm_A_cross_probe": {
            "per_probe_dominance": a1_per_probe,
            "per_probe_ub_blocks": a2_per_probe,
            "cross_probe_blocks_only_agreement": cross_probe_blk_corrs,
            "qwen_scale_ratio_diagnosis": {
                "observed_gpt2_over_qwen_mean": float(np.mean(obs_ratios)),
                "observed_gpt2_over_qwen_range": [float(min(obs_ratios)), float(max(obs_ratios))],
                "cf_arch_predicted_ratio_mean": float(np.mean(cf_arch_ratios)),
                "cf_act_predicted_ratio_mean": float(np.mean(cf_act_ratios)),
            },
        },
        "arm_B_zero_epoch_ablation": {
            "gpt2_real11_full_0ep_vs_5ep": b1_agree,
            "gpt2_real11_blocks_0ep_vs_5ep": b2_agree,
            "gpt2_real11_median_sec_5ep": float(np.median(t5_sec)),
            "gpt2_real11_median_sec_0ep": float(np.median(t0_sec)),
            "gpt2_real11_median_speedup": speedup_median,
            "gpt2_real11_per_corpus_median_speedup": speedup_per_corpus_median,
            "gpt2_ub_0ep_blocks_only": ub0_blk,
            "gpt2_min_real11_0ep_blocks_only": float(min(g0_blk)),
            "gpt2_lb_5ep_full": lb5_rec["full"]["mean"],
            "gpt2_lb_0ep_full": lb0_rec["full"]["mean"],
            "by_probe_real8_n15": ep0_vs_ep5_by_probe,
        },
        "arm_C1_ginc_zero_xor": {
            "max_input_full_xor_across_17": float(max_ginc_input_xor),
            "max_fisher_emb_xor_across_17": float(max_ginc_emb_xor),
            "variety_K10_minus_K1_blocks_only": c1_var_test,
            "duplication_K20_minus_K1_blocks_only": c1_dup_test,
            "disparity_eps1_minus_eps0_blocks_only": c1_disp_test,
            "per_condition": {
                k: {
                    "sweep": r["sweep"],
                    "param": r["param"],
                    "full_mean": r["full"]["mean"],
                    "full_ci95": r["full"]["ci95"],
                    "blocks_only_mean": r["blocks_only"]["mean"],
                    "blocks_only_ci95": r["blocks_only"]["ci95"],
                    "emb_pct": r["additive_contrib"]["emb_pct"],
                    "emb_xor_pct": r["additive_contrib"]["emb_xor_pct"],
                    "emb_both_pct": r["additive_contrib"]["emb_both_pct"],
                    "pos_pct": r["additive_contrib"]["pos_pct"],
                    "blocks_pct": r["additive_contrib"]["blocks_pct"],
                    "input_xor_mean": r["input_overlap"]["input_full_xor_mean"],
                }
                for k, r in ginc_recs.items()
            },
        },
        "arm_C2_fixed_corpus_batching": {
            "exact_20c10_perm_blocks_only": c2_perm_blk,
            "exact_20c10_perm_full": c2_perm_full,
            "semantic_minus_uniform_blocks_only_welch": c2_sem_vs_uni_blk,
            "per_condition": {
                c: {
                    "full_mean": batch_recs[c]["full"]["mean"],
                    "full_ci95": batch_recs[c]["full"]["ci95"],
                    "blocks_only_mean": batch_recs[c]["blocks_only"]["mean"],
                    "blocks_only_ci95": batch_recs[c]["blocks_only"]["ci95"],
                    "emb_pct": batch_recs[c]["additive_contrib"]["emb_pct"],
                    "emb_xor_pct": batch_recs[c]["additive_contrib"]["emb_xor_pct"],
                    "blocks_pct": batch_recs[c]["additive_contrib"]["blocks_pct"],
                }
                for c in batch_conds
            },
        },
    }
    (args.out_dir / "exp17_summary.json").write_text(json.dumps(summary, indent=2))

    # Write clean CSV tables
    with open(args.out_dir / "exp17_arm_a_cross_probe.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["probe", "corpus", "epochs", "full_mean", "emb_pct", "emb_xor_pct", "emb_both_pct", "blocks_pct", "blocks_only_mean", "blocks_only_se", "cf_arch", "cf_act", "non_input_prefix_rows_max"])
        for pr in PROBES_4:
            for ep in (5, 0):
                for c in REAL_8 + ["lb", "ub"]:
                    r = get_pc(pr, c, ep, 15)
                    ac = r["additive_contrib"]
                    w.writerow([
                        pr, c, ep,
                        f"{r['full']['mean']:.6f}",
                        f"{ac['emb_pct']:.3f}",
                        f"{ac['emb_xor_pct']:.3f}",
                        f"{ac['emb_both_pct']:.3f}",
                        f"{ac['blocks_pct']:.3f}",
                        f"{r['blocks_only']['mean']:.6f}",
                        f"{r['blocks_only']['se_jack']:.6f}",
                        f"{r['support_stats']['closed_form_xor_arch']:.6f}",
                        f"{r['support_stats']['closed_form_xor_act']:.6f}",
                        r["input_overlap"]["max_non_input_prefix_active_rows"],
                    ])

    with open(args.out_dir / "exp17_arm_b_gpt2_0ep_vs_5ep.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["corpus", "n_batches", "full_5ep", "full_0ep", "blocks_5ep", "blocks_0ep", "emb_pct_5ep", "emb_pct_0ep", "sec_5ep", "sec_0ep", "speedup"])
        for c in REAL_11 + ["lb", "ub"]:
            nb = 15 if c in ("lb", "ub") else 20
            r5 = get_pc("gpt2", c, 5, nb)
            r0 = get_pc("gpt2", c, 0, nb)
            s5 = r5["timing"]["total_sec"]
            s0 = r0["timing"]["total_sec"]
            w.writerow([
                c, nb,
                f"{r5['full']['mean']:.6f}",
                f"{r0['full']['mean']:.6f}",
                f"{r5['blocks_only']['mean']:.6f}",
                f"{r0['blocks_only']['mean']:.6f}",
                f"{r5['additive_contrib']['emb_pct']:.3f}",
                f"{r0['additive_contrib']['emb_pct']:.3f}",
                f"{s5:.2f}",
                f"{s0:.2f}",
                f"{s5 / max(1e-9, s0):.2f}",
            ])

    # Render 4-panel publication figure
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    plt.subplots_adjust(wspace=0.26, hspace=0.34)

    # Panel A: Cross-probe additive decomposition (mean across 8 real corpora)
    ax = axes[0, 0]
    p_labels = ["GPT-2\n(tied)", "GPT-2\n(untied)", "Pythia-160M\n(untied)", "Qwen2.5-0.5B\n(tied, 4.2x blk)"]
    xor_m = [np.mean([get_pc(pr, c, 5, 15)["additive_contrib"]["emb_xor_pct"] for c in REAL_8]) for pr in PROBES_4]
    sh_m = [
        np.mean([
            get_pc(pr, c, 5, 15)["additive_contrib"]["emb_both_pct"]
            + get_pc(pr, c, 5, 15)["additive_contrib"]["emb_below_1e8_pct"]
            for c in REAL_8
        ])
        for pr in PROBES_4
    ]
    blk_m = [
        np.mean([
            get_pc(pr, c, 5, 15)["additive_contrib"]["blocks_pct"]
            + get_pc(pr, c, 5, 15)["additive_contrib"]["pos_pct"]
            for c in REAL_8
        ])
        for pr in PROBES_4
    ]
    x_pos = np.arange(len(PROBES_4))
    ax.bar(x_pos, xor_m, width=0.55, color="#1f77b4", label="Emb. disjoint XOR")
    ax.bar(x_pos, sh_m, width=0.55, bottom=xor_m, color="#6baed6", label="Emb. shared + <=1e-8")
    ax.bar(x_pos, blk_m, width=0.55, bottom=np.array(xor_m) + np.array(sh_m), color="#ff7f0e", label="Blocks (+ pos)")
    ax.axhline(75.0, color="#333333", linestyle="--", linewidth=1.0, label="75% pre-reg gate")
    for idx in range(len(PROBES_4)):
        tot_e = xor_m[idx] + sh_m[idx]
        ax.text(idx, tot_e - 6.5, f"{tot_e:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(p_labels, fontsize=8.5)
    ax.set_ylabel("Share of Full Task2Vec (%)", fontsize=9.5)
    ax.set_ylim(0, 106)
    ax.set_title("(A) Token-Embedding Share Across Probes (8 Real Corpora)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel B: 0-Epoch Frozen vs 5-Epoch Adapted on GPT-2 across 11 real corpora
    ax = axes[0, 1]
    ax.scatter(g5_full, g0_full, s=48, color="#2ca02c", edgecolor="black", linewidth=0.6, zorder=3)
    lo = min(min(g5_full), min(g0_full)) - 0.008
    hi = max(max(g5_full), max(g0_full)) + 0.008
    ax.plot([lo, hi], [lo, hi], "--", color="#666666", linewidth=1.0, label="y = x identity")
    for c, xv, yv in zip(REAL_11, g5_full, g0_full):
        if c in ("uspto", "pubmed", "uspto_pubmed_mix", "wikitext103", "c4", "slimpajama"):
            short = {"uspto": "USPTO", "pubmed": "PubMed", "uspto_pubmed_mix": "Mix", "wikitext103": "WT103", "c4": "C4", "slimpajama": "SlimPJ"}[c]
            ax.annotate(short, (xv, yv), xytext=(4, -3), textcoords="offset points", fontsize=7.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("5-Epoch Head-Adapted GPT-2 Task2Vec", fontsize=9.5)
    ax.set_ylabel("0-Epoch Frozen-Probe GPT-2 Task2Vec", fontsize=9.5)
    ax.set_title(
        f"(B) 0-Epoch vs. 5-Epoch Equivalence (r={b1_agree['pearson_r']:.4f}, rho={b1_agree['spearman_rho']:.4f}, {speedup_median:.1f}x faster)",
        fontsize=9.6,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=8)

    # Panel C: Zero-XOR GINC BLOCKS_ONLY variety vs duplication falsification
    ax = axes[1, 0]
    ks = [1, 2, 5, 10, 20]
    var_means = [ginc_recs[f"variety_K{k}"]["blocks_only"]["mean"] for k in ks]
    var_lo = [var_means[i] - ginc_recs[f"variety_K{ks[i]}"]["blocks_only"]["ci95"][0] for i in range(len(ks))]
    var_hi = [ginc_recs[f"variety_K{ks[i]}"]["blocks_only"]["ci95"][1] - var_means[i] for i in range(len(ks))]
    dup_means = [ginc_recs[f"dup_K{k}"]["blocks_only"]["mean"] for k in ks]
    dup_lo = [dup_means[i] - ginc_recs[f"dup_K{ks[i]}"]["blocks_only"]["ci95"][0] for i in range(len(ks))]
    dup_hi = [dup_means[i] - ginc_recs[f"dup_K{ks[i]}"]["blocks_only"]["ci95"][0] for i in range(len(ks))]
    dup_hi = [ginc_recs[f"dup_K{ks[i]}"]["blocks_only"]["ci95"][1] - dup_means[i] for i in range(len(ks))]
    xk = np.arange(len(ks))
    ax.errorbar(xk - 0.04, var_means, yerr=[var_lo, var_hi], fmt="-o", color="#d62728", capsize=3.5, label="Distinct HMM concepts (Variety)")
    ax.errorbar(xk + 0.04, dup_means, yerr=[dup_lo, dup_hi], fmt="--s", color="#7f7f7f", capsize=3.5, label="Duplicated concept 0 (Control)")
    ax.set_xticks(xk)
    ax.set_xticklabels([f"K={k}" for k in ks], fontsize=8.5)
    ax.set_ylabel("BLOCKS_ONLY Task2Vec (t_14 95% CI)", fontsize=9.5)
    ax.set_title(
        f"(C) Zero-XOR GINC (~99.5% Blocks; K=10 vs K=1 p={p_c1_raw:.2f}, NS)",
        fontsize=9.6,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=8)

    # Panel D: Fixed-Corpus (10,240 docs) BLOCKS_ONLY batching & cross-domain curvature
    ax = axes[1, 1]
    b_names = ["Uniform\n50/50", "Length\nSorted", "Pure-Source\nAll Pairs", "Semantic\nClustered", "Cross-Domain\nUSPTO x PubMed"]
    b_vals = [
        batch_recs["uniform_interleaved"]["blocks_only"]["mean"],
        batch_recs["length_sorted"]["blocks_only"]["mean"],
        batch_recs["source_homogeneous"]["blocks_only"]["mean"],
        batch_recs["semantic_clustered"]["blocks_only"]["mean"],
        c2_perm_blk["cross_uspto_pubmed_mean"],
    ]
    b_errs_lo = [
        b_vals[0] - batch_recs["uniform_interleaved"]["blocks_only"]["ci95"][0],
        b_vals[1] - batch_recs["length_sorted"]["blocks_only"]["ci95"][0],
        b_vals[2] - batch_recs["source_homogeneous"]["blocks_only"]["ci95"][0],
        b_vals[3] - batch_recs["semantic_clustered"]["blocks_only"]["ci95"][0],
        0.0,
    ]
    b_errs_hi = [
        batch_recs["uniform_interleaved"]["blocks_only"]["ci95"][1] - b_vals[0],
        batch_recs["length_sorted"]["blocks_only"]["ci95"][1] - b_vals[1],
        batch_recs["source_homogeneous"]["blocks_only"]["ci95"][1] - b_vals[2],
        batch_recs["semantic_clustered"]["blocks_only"]["ci95"][1] - b_vals[3],
        0.0,
    ]
    xb = np.arange(len(b_names))
    colors_d = ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#ff7f0e"]
    ax.bar(xb, b_vals, width=0.58, color=colors_d, edgecolor="black", linewidth=0.6)
    ax.errorbar(xb[:4], b_vals[:4], yerr=[b_errs_lo[:4], b_errs_hi[:4]], fmt="none", ecolor="black", capsize=3.5, linewidth=1.0)
    ax.axhline(c2_perm_blk["within_uspto_mean"], color="#555555", linestyle=":", linewidth=1.0, label=f"Within-USPTO ({c2_perm_blk['within_uspto_mean']:.4f})")
    ax.axhline(c2_perm_blk["within_pubmed_mean"], color="#2ca02c", linestyle="-.", linewidth=1.0, label=f"Within-PubMed ({c2_perm_blk['within_pubmed_mean']:.4f})")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_names, fontsize=8.0)
    ax.set_ylabel("BLOCKS_ONLY Task2Vec (83,712 filters)", fontsize=9.5)
    ax.set_title(
        f"(D) Fixed 10,240 Docs: Cross-Domain Blocks Jump (exact p={p_c2_raw:.2e})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=7.8)

    for ext in ("png", "pdf"):
        out_p = args.plots_dir / f"exp17_cross_probe_ablation_and_regimes.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("EXP17 VERDICTS:", json.dumps(verdicts, indent=2), flush=True)
    print("EXP17 HOLM P:", json.dumps(holm_p, indent=2), flush=True)


if __name__ == "__main__":
    main()
