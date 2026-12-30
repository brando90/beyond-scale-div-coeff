"""Deterministic verification tests for Exp 16 (Task2Vec wte support anatomy & Exp 15 inversion)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cosine as sp_cos

REPO = Path(__file__).resolve().parents[1]
ZIP_ROOT = Path(__file__).resolve().parents[2]
_REPO_EXP16 = REPO / "experiments" / "16_task2vec_wte_support_anatomy_and_exp15_inversion_start_28Dec2026" / "outputs"
if _REPO_EXP16.exists():
    EXP16_OUT = _REPO_EXP16
    EXP15_GATE = REPO / "experiments" / "15_prechecked_topic_length_matched_div_pairs_20Dec2026" / "outputs_gate"
    EXP14_T2V = REPO / "experiments" / "14_same_support_div_sweep_fixed_budget_13Dec2026" / "outputs_A1" / "t2v"
    EXP11_A2 = REPO / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026" / "outputs" / "a2"
else:
    # Extracted anonymous supplementary archive layout (`section3_13_controls/tests/test_exp16_wte_anatomy.py`)
    EXP16_OUT = REPO / "wte_layer_anatomy" / "outputs"
    EXP15_GATE = REPO / "topic_length_matched_gate"
    EXP14_T2V = REPO / "fixed_composition_cluster" / "t2v"
    EXP11_A2 = ZIP_ROOT / "outputs" / "a2"
EXP11_ZIP = REPO / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026" / "tmlr_10746_anonymous_supplementary.zip"


def _load_exp11_a2_json(filename: str) -> dict:
    p = EXP11_A2 / filename
    if p.exists():
        return json.loads(p.read_text())
    with zipfile.ZipFile(EXP11_ZIP) as zf:
        for member in zf.namelist():
            if member.endswith(f"/a2/{filename}") or member == f"outputs/a2/{filename}":
                return json.loads(zf.read(member).decode("utf-8"))
    raise FileNotFoundError(f"{filename} not found in {EXP11_A2} or {EXP11_ZIP}")


def test_algebraic_cosine_additive_identity():
    """Verify d_cos(u, v) == 0.5 * sum((u_hat - v_hat)^2) splits additively over disjoint coordinate groups."""
    rng = np.random.default_rng(0)
    h0 = rng.exponential(scale=1e-4, size=1000)
    h1 = rng.exponential(scale=1e-4, size=1000)
    h0[:100] = 0.0
    h1[100:200] = 0.0
    u = h0 / (h0 + h1 + 1e-8)
    v = h1 / (h0 + h1 + 1e-8)
    uh = u / np.linalg.norm(u)
    vh = v / np.linalg.norm(v)
    sq = 0.5 * (uh - vh) ** 2
    d_sp = float(sp_cos(u, v))
    assert abs(d_sp - float(sq.sum())) < 1e-13
    assert abs(float(sq[:400].sum() + sq[400:].sum()) - d_sp) < 1e-13


def test_exp16_matches_all_committed_exp11_exp14_and_exp15_jsons():
    hess = json.loads((EXP16_OUT / "exp16_hess.json").read_text())
    summary = json.loads((EXP16_OUT / "exp16_summary.json").read_text())

    # Exact identity error across all 51 analyzed Hessian matrices (48 unique .npy files)
    assert summary["n_hessian_runs_analyzed"] == 51
    assert summary["max_algebraic_identity_err"] < 1e-12

    # 1. Cross-check all 13 Exp 11 A2 seed-42 runs (float32-saved .npy vs float64 division agrees < 1e-6)
    for name, rec in hess["exp11_a2_seed42"].items():
        ref = _load_exp11_a2_json(f"{name}_seed42.json")
        assert abs(rec["full"]["mean"] - ref["task2vec"]["mean"]) < 1e-6
        assert abs(rec["full"]["se_jack"] - ref["task2vec"]["se_jack"]) < 1e-6

    # 2. Cross-check all 6 Exp 11 A2 seed-43/44 N=15 runs
    for corp in ("pubmed", "c4", "fineweb_edu"):
        for sd in ("43", "44"):
            rec = hess["exp11_a2_multiseed_n15"][corp][sd]
            ref = _load_exp11_a2_json(f"{corp}_seed{sd}.json")
            assert abs(rec["full"]["mean"] - ref["task2vec"]["mean"]) < 1e-6
            assert abs(rec["full"]["se_jack"] - ref["task2vec"]["se_jack"]) < 1e-6

    # 3. Cross-check all 5 Exp 14 A1 seed-42 runs
    for arm, rec in hess["exp14_a1_seed42"].items():
        ref = json.loads((EXP14_T2V / f"{arm}_seed42.json").read_text())
        assert abs(rec["full"]["mean"] - ref["task2vec"]["mean"]) < 1e-6
        assert abs(rec["full"]["se_jack"] - ref["task2vec"]["se_jack"]) < 1e-6

    # 4. Cross-check all 24 Exp 15 gate runs
    for phase, sd in [("screen", 42), ("confirm", 1042)]:
        for j in range(6):
            for kind in ("low", "high"):
                arm = f"{kind}{j}"
                rec = hess["exp15"][phase][arm]
                ref = json.loads((EXP15_GATE / phase / f"{arm}_seed{sd}.json").read_text())
                assert abs(rec["full"]["mean"] - ref["task2vec"]["mean"]) < 1e-6
                assert abs(rec["full"]["se_jack"] - ref["task2vec"]["se_jack"]) < 1e-6


def test_exp16_key_scientific_assertions():
    summary = json.loads((EXP16_OUT / "exp16_summary.json").read_text())
    lex = json.loads((EXP16_OUT / "exp16_lex.json").read_text())

    # 1. All wte = 94.9%-96.7%, strictly disjoint wte XOR = 70.6%-76.0%, closed-form XOR rho=1.0
    e11 = summary["exp11_a2_real_11"]
    assert 94.0 < e11["wte_pct_range"][0] and e11["wte_pct_range"][1] < 97.5
    assert 70.0 < e11["wte_xor_pct_range"][0] and e11["wte_xor_pct_range"][1] < 77.0
    assert e11["rho_full_vs_closed_form_xor"] == 1.0
    assert e11["r_full_vs_closed_form_xor"] > 0.99

    # 2. Excluding wte/wpe drops UB below every real corpus
    assert e11["ub_blocks_only"] < e11["min_real_blocks_only"]

    # 3. Exp 15 confirm: all 6 full gaps < 0; all wte = 98%-111%; wte XOR alone = 81%-91%; blocks positive 5/6
    c15 = summary["exp15_inversion"]["confirm"]
    assert c15["full_gap_range"][1] < 0.0
    assert c15["wte_share_of_gap_pct_range"][0] > 95.0
    assert 80.0 < c15["wte_xor_share_of_gap_pct_range"][0] and c15["wte_xor_share_of_gap_pct_range"][1] < 92.0
    assert c15["blk_only_gap_pos_count"] == 5

    # 4. Within-length partial correlation of SVD-100 centroid distance with TTR is strictly negative in both domains
    for dom in ("uspto", "pubmed"):
        assert lex["full_pool_svd_ttr"][dom]["partial_r_disp_ttr_given_loglen"] < -0.15
