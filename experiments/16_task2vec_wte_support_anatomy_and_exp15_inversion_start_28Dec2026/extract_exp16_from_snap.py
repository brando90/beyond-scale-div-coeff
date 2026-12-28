"""Exp 16: Extract exact Task2Vec wte/wpe/blocks decomposition and lexical-XOR anatomy from saved artifacts.

Runs in two lightweight CPU modes with explicit directory arguments:
  --mode hess  (--exp11-a2-dir, --exp14-t2v-dir, --exp15-out-dir)
  --mode lex   (--exp14-data-dir, --exp15-cand-dir, --exp15-out-dir)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.spatial.distance import cosine as sp_cos

P_GPT2 = 134993
N_WTE = 50257
N_WPE = 1024
N_BLK = P_GPT2 - N_WTE - N_WPE  # 83,712
N_BLK_ACTIVE_TYPICAL = 81830.0  # empirical active block coords (>1e-8) in GPT-2

MASK_WTE = np.zeros(P_GPT2, dtype=bool)
MASK_WTE[:N_WTE] = True
MASK_WPE = np.zeros(P_GPT2, dtype=bool)
MASK_WPE[N_WTE : N_WTE + N_WPE] = True
MASK_BLK = ~(MASK_WTE | MASK_WPE)


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def jackknife_u(D: np.ndarray) -> tuple[float, float, list[float]]:
    n = D.shape[0]
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    tot = float(D.sum())
    mu = tot / (n * (n - 1))
    rs = D.sum(axis=1)
    loo = (tot - 2.0 * rs) / ((n - 1) * (n - 2))
    se = math.sqrt(max(0.0, ((n - 1.0) / n) * float(np.sum((loo - loo.mean()) ** 2))))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return float(mu), float(se), [float(mu - t_crit * se), float(mu + t_crit * se)]


def decompose_hessian_matrix(H: np.ndarray) -> dict:
    """Exact additive decomposition of Task2Vec normalized-Fisher cosine distance."""
    assert H.ndim == 2 and H.shape[1] == P_GPT2, f"Unexpected H shape: {H.shape}"
    n = H.shape[0]
    D_full = np.zeros((n, n), dtype=np.float64)
    D_wte_only = np.zeros((n, n), dtype=np.float64)
    D_wpe_only = np.zeros((n, n), dtype=np.float64)
    D_blk_only = np.zeros((n, n), dtype=np.float64)

    c_wte, c_wte_xor, c_wte_both, c_wte_low, c_wpe, c_blk = [], [], [], [], [], []
    xor_cnts, both_cnts, blk_act_cnts, closed_form_vals = [], [], [], []
    max_identity_err = 0.0

    for i in range(n):
        for j in range(i + 1, n):
            h0 = H[i].astype(np.float64)
            h1 = H[j].astype(np.float64)
            denom = h0 + h1 + 1e-8
            u = h0 / denom
            v = h1 / denom
            nu = float(np.linalg.norm(u))
            nv = float(np.linalg.norm(v))
            uh = u / nu
            vh = v / nv
            sq = 0.5 * (uh - vh) ** 2
            d_id = float(sq.sum())
            d_sp = float(sp_cos(u, v))
            max_identity_err = max(max_identity_err, abs(d_id - d_sp))
            D_full[i, j] = D_full[j, i] = d_sp

            D_wte_only[i, j] = D_wte_only[j, i] = float(sp_cos(u[MASK_WTE], v[MASK_WTE]))
            D_wpe_only[i, j] = D_wpe_only[j, i] = float(sp_cos(u[MASK_WPE], v[MASK_WPE]))
            D_blk_only[i, j] = D_blk_only[j, i] = float(sp_cos(u[MASK_BLK], v[MASK_BLK]))

            c_wte.append(float(sq[MASK_WTE].sum()))
            c_wpe.append(float(sq[MASK_WPE].sum()))
            c_blk.append(float(sq[MASK_BLK].sum()))

            a0 = h0[MASK_WTE] > 1e-8
            a1 = h1[MASK_WTE] > 1e-8
            sq_w = sq[MASK_WTE]
            c_wte_xor.append(float(sq_w[a0 ^ a1].sum()))
            c_wte_both.append(float(sq_w[a0 & a1].sum()))
            c_wte_low.append(float(sq_w[(~a0) & (~a1)].sum()))

            nx = float((a0 ^ a1).sum())
            nb = float((a0 & a1).sum())
            nb_blk = float(((h0[MASK_BLK] > 1e-8) & (h1[MASK_BLK] > 1e-8)).sum())
            xor_cnts.append(nx)
            both_cnts.append(nb)
            blk_act_cnts.append(nb_blk)
            closed_form_vals.append((0.5 * nx) / (0.5 * nx + 0.25 * nb + 0.25 * N_BLK_ACTIVE_TYPICAL))

    mu_full, se_full, ci_full = jackknife_u(D_full)
    mu_wte_o, se_wte_o, ci_wte_o = jackknife_u(D_wte_only)
    mu_wpe_o, se_wpe_o, ci_wpe_o = jackknife_u(D_wpe_only)
    mu_blk_o, se_blk_o, ci_blk_o = jackknife_u(D_blk_only)

    mw = float(np.mean(c_wte))
    mwx = float(np.mean(c_wte_xor))
    mwb = float(np.mean(c_wte_both))
    mwl = float(np.mean(c_wte_low))
    mwp = float(np.mean(c_wpe))
    mbk = float(np.mean(c_blk))

    return {
        "n_batches": int(n),
        "n_pairs": int(n * (n - 1) // 2),
        "max_identity_err": float(max_identity_err),
        "full": {"mean": mu_full, "se_jack": se_full, "ci95": ci_full},
        "wte_only": {"mean": mu_wte_o, "se_jack": se_wte_o, "ci95": ci_wte_o},
        "wpe_only": {"mean": mu_wpe_o, "se_jack": se_wpe_o, "ci95": ci_wpe_o},
        "blocks_only": {"mean": mu_blk_o, "se_jack": se_blk_o, "ci95": ci_blk_o},
        "additive_contrib": {
            "wte": mw,
            "wte_xor": mwx,
            "wte_both": mwb,
            "wte_below_1e8": mwl,
            "wpe": mwp,
            "blocks": mbk,
            "wte_pct": 100.0 * mw / mu_full,
            "wte_xor_pct": 100.0 * mwx / mu_full,
            "wte_both_pct": 100.0 * mwb / mu_full,
            "wpe_pct": 100.0 * mwp / mu_full,
            "blocks_pct": 100.0 * mbk / mu_full,
        },
        "support_stats": {
            "wte_active_per_batch": float((H[:, MASK_WTE] > 1e-8).sum(axis=1).mean()),
            "wte_xor_mean": float(np.mean(xor_cnts)),
            "wte_both_mean": float(np.mean(both_cnts)),
            "blk_both_active_mean": float(np.mean(blk_act_cnts)),
            "closed_form_xor": float(np.mean(closed_form_vals)),
        },
    }


def run_hess_mode(out_path: Path, e11_a2: Path, e14_t2v: Path, e15_out: Path) -> None:

    out: dict = {
        "schema": "exp16_hess_v1",
        "gpt2_coords": {"total": P_GPT2, "wte": N_WTE, "wpe": N_WPE, "blocks": N_BLK},
        "exp11_a2_seed42": {},
        "exp11_a2_multiseed_n15": {},
        "exp14_a1_seed42": {},
        "exp15": {"screen": {}, "confirm": {}},
    }

    for f in sorted(e11_a2.glob("*_seed42_t2v_hess.npy")):
        name = f.name.replace("_seed42_t2v_hess.npy", "")
        H = np.load(f)
        res = decompose_hessian_matrix(H)
        res["sha256_16"] = sha256_prefix(f)
        jpath = e11_a2 / f"{name}_seed42.json"
        if jpath.exists():
            jd = json.loads(jpath.read_text())
            res["reported_task2vec_mean"] = jd["task2vec"]["mean"]
            res["task2vec_final_loss_mean"] = jd.get("task2vec_final_loss_mean")
        out["exp11_a2_seed42"][name] = res

    for corp in ["pubmed", "c4", "fineweb_edu"]:
        out["exp11_a2_multiseed_n15"][corp] = {}
        for sd in [42, 43, 44]:
            f = e11_a2 / f"{corp}_seed{sd}_t2v_hess.npy"
            if not f.exists():
                continue
            H = np.load(f)[:15]
            res = decompose_hessian_matrix(H)
            res["sha256_16"] = sha256_prefix(f)
            out["exp11_a2_multiseed_n15"][corp][str(sd)] = res

    for f in sorted(e14_t2v.glob("*_seed42_t2v_hess.npy")):
        name = f.name.replace("_seed42_t2v_hess.npy", "")
        H = np.load(f)
        res = decompose_hessian_matrix(H)
        res["sha256_16"] = sha256_prefix(f)
        out["exp14_a1_seed42"][name] = res

    for phase, sd in [("screen", 42), ("confirm", 1042)]:
        for j in range(6):
            for kind in ["low", "high"]:
                arm = f"{kind}{j}"
                f = e15_out / phase / f"{arm}_seed{sd}_t2v_hess.npy"
                H = np.load(f)
                res = decompose_hessian_matrix(H)
                res["sha256_16"] = sha256_prefix(f)
                jpath = e15_out / phase / f"{arm}_seed{sd}.json"
                if jpath.exists():
                    jd = json.loads(jpath.read_text())
                    res["reported_task2vec_mean"] = jd["task2vec"]["mean"]
                    res["task2vec_final_loss_mean"] = jd.get("task2vec_final_loss_mean")
                out["exp15"][phase][arm] = res

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_path} ({out_path.stat().st_size} bytes)")


def run_lex_mode(out_path: Path, D14: Path, CAND15: Path, OUT15: Path) -> None:
    import scipy.sparse as sp
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfTransformer
    from transformers import AutoTokenizer

    EOT = 50256
    tok = AutoTokenizer.from_pretrained("gpt2")

    out: dict = {
        "schema": "exp16_lex_v1",
        "full_pool_svd_ttr": {},
        "exp15_arms_4p8m": {"uspto": {}, "pubmed": {}},
        "exp15_cache_128tok": {"screen": {}, "confirm": {}},
        "exp15_input_vs_fisher_overlap_confirm": {},
        "exp14_cache_128tok": {},
    }

    # 1. Exact full-pool SVD-100 centroid distance vs TTR partial correlation
    for dom in ["uspto", "pubmed"]:
        arr = np.fromfile(D14 / f"{dom}_train.bin", dtype=np.uint16)
        cut = np.where(arr == EOT)[0] + 1
        s = np.concatenate([[0], cut[:-1]])
        docs_idx = list(zip(s.tolist(), cut.tolist()))
        rows = np.concatenate([np.full(e - a, i) for i, (a, e) in enumerate(docs_idx)])
        cols = arr[: docs_idx[-1][1]].astype(np.int64)
        X = sp.csr_matrix((np.ones_like(rows, dtype=np.float32), (rows, cols)), shape=(len(docs_idx), 50257))
        X.sum_duplicates()
        Xt = TfidfTransformer(sublinear_tf=True).fit_transform(X)
        Z_raw = TruncatedSVD(100, random_state=0).fit_transform(Xt)
        z_norm = np.linalg.norm(Z_raw, axis=1)
        Z = Z_raw / (z_norm[:, None] + 1e-9)
        lab = MiniBatchKMeans(16, random_state=0, n_init=5, batch_size=4096).fit(Z)
        C = lab.cluster_centers_
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        disp = 1.0 - (Z * C[lab.labels_]).sum(axis=1)
        lens = np.array([e - a for a, e in docs_idx], dtype=np.float64)
        uniq_per_doc = np.diff(X.indptr).astype(np.float64)
        ttr = uniq_per_doc / np.maximum(lens, 1.0)
        logl = np.log(np.maximum(lens, 1.0))

        r_dt, p_dt = stats.pearsonr(disp, ttr)
        rho_dt, p_rho = stats.spearmanr(disp, ttr)
        r_dl = float(stats.pearsonr(disp, logl)[0])
        r_tl = float(stats.pearsonr(ttr, logl)[0])
        r_part_ttr = float((r_dt - r_dl * r_tl) / math.sqrt((1.0 - r_dl**2) * (1.0 - r_tl**2)))
        # Exact t-stat for partial r with df = N - 3
        df = len(docs_idx) - 3
        t_part = r_part_ttr * math.sqrt(df / max(1e-12, 1.0 - r_part_ttr**2))
        p_part = float(2.0 * stats.t.sf(abs(t_part), df=df))

        # Within-stratum (16 clusters x 20 length bins) sign check: does near-half have higher mean TTR than far-half?
        qs = np.quantile(lens, np.arange(1, 20) / 20.0)
        lq = np.searchsorted(qs, lens, side="right")
        strat = lab.labels_ * 20 + lq
        strat_near_gt_far = 0
        strat_total = 0
        for st_id in np.unique(strat):
            idx = np.where(strat == st_id)[0]
            if len(idx) < 4:
                continue
            med_d = np.median(disp[idx])
            near_m = ttr[idx[disp[idx] <= med_d]].mean()
            far_m = ttr[idx[disp[idx] > med_d]].mean()
            if np.isfinite(near_m) and np.isfinite(far_m):
                strat_total += 1
                if near_m > far_m:
                    strat_near_gt_far += 1

        out["full_pool_svd_ttr"][dom] = {
            "n_docs": int(len(docs_idx)),
            "r_disp_ttr": float(r_dt),
            "p_disp_ttr": float(p_dt),
            "rho_disp_ttr": float(rho_dt),
            "r_disp_loglen": r_dl,
            "r_ttr_loglen": r_tl,
            "partial_r_disp_ttr_given_loglen": r_part_ttr,
            "partial_t_stat": float(t_part),
            "partial_p_val": p_part,
            "r_disp_z_raw_norm": float(stats.pearsonr(disp, z_norm)[0]),
            "r_z_raw_norm_ttr": float(stats.pearsonr(z_norm, ttr)[0]),
            "strata_near_ttr_gt_far": int(strat_near_gt_far),
            "strata_total": int(strat_total),
        }

    # 2. Full 4.8M-token Exp 15 arm stats (all 6 pairs x 2 domains)
    for dom in ["uspto", "pubmed"]:
        for j in range(6):
            for kind in ["low", "high"]:
                arm = f"{kind}{j}"
                arr = np.fromfile(CAND15 / f"{arm}_{dom}.bin", dtype=np.uint16)
                cut = np.where(arr == EOT)[0] + 1
                s = np.concatenate([[0], cut[:-1]])
                docs = [arr[a:b] for a, b in zip(s.tolist(), cut.tolist()) if b - a > 1]
                ttrs = np.array([len(set(d.tolist())) / len(d) for d in docs], dtype=np.float64)
                out["exp15_arms_4p8m"][dom][arm] = {
                    "tokens": int(len(arr)),
                    "n_docs": int(len(docs)),
                    "total_uniq_tokens": int(len(set(arr.tolist()))),
                    "mean_doc_ttr": float(ttrs.mean()),
                    "median_doc_ttr": float(np.median(ttrs)),
                }

    def cache_lex_stats(cache_json: Path) -> tuple[dict, list[set[int]]]:
        d = json.loads(cache_json.read_text())
        enc = tok(d["texts"], truncation=True, max_length=128)["input_ids"]
        b_vocabs, b_d1, b_d2, b_ent, b_eot = [], [], [], [], []
        sets: list[set[int]] = []
        all_toks: set[int] = set()
        for b in range(20):
            chunk = enc[b * 512 : (b + 1) * 512]
            c1 = collections.Counter()
            c2 = collections.Counter()
            t1 = 0
            t2 = 0
            eots = 0
            for seq in chunk:
                c1.update(seq)
                t1 += len(seq)
                eots += seq.count(EOT)
                if len(seq) >= 2:
                    c2.update(zip(seq[:-1], seq[1:]))
                    t2 += len(seq) - 1
            s_b = set(c1.keys())
            sets.append(s_b)
            all_toks |= s_b
            b_vocabs.append(len(s_b))
            b_d1.append(len(c1) / t1)
            b_d2.append(len(c2) / t2)
            p = np.array(list(c1.values()), dtype=np.float64) / t1
            b_ent.append(float(-np.sum(p * np.log(p))))
            b_eot.append(eots / 512.0)
        xors = [len(sets[i] ^ sets[j]) for i in range(20) for j in range(i + 1, 20)]
        boths = [len(sets[i] & sets[j]) for i in range(20) for j in range(i + 1, 20)]
        xm = float(np.mean(xors))
        bm = float(np.mean(boths))
        analytic = (0.5 * xm) / (0.5 * xm + 0.25 * bm + 0.25 * N_BLK_ACTIVE_TYPICAL)
        return {
            "total_vocab": int(len(all_toks)),
            "mean_batch_vocab": float(np.mean(b_vocabs)),
            "lex_xor_mean": xm,
            "lex_both_mean": bm,
            "analytic_lex_xor": float(analytic),
            "distinct_1": float(np.mean(b_d1)),
            "distinct_2": float(np.mean(b_d2)),
            "unigram_entropy": float(np.mean(b_ent)),
            "eot_per_window": float(np.mean(b_eot)),
        }, sets

    # 3. Exp 15 screen & confirm 128-token caches + confirm input-vs-Fisher overlap
    for phase, sub, sd in [("screen", "t2v_screen", 42), ("confirm", "t2v_confirm", 1042)]:
        for j in range(6):
            for kind in ["low", "high"]:
                arm = f"{kind}{j}"
                st, sets = cache_lex_stats(CAND15 / sub / f"{arm}.json")
                out["exp15_cache_128tok"][phase][arm] = st
                if phase == "confirm":
                    H = np.load(OUT15 / "confirm" / f"{arm}_seed{sd}_t2v_hess.npy")
                    ov, inp_only, mc_only = [], [], []
                    for b in range(20):
                        fset = set(np.where(H[b, :N_WTE] > 1e-8)[0].tolist())
                        ov.append(len(sets[b] & fset))
                        inp_only.append(len(sets[b] - fset))
                        mc_only.append(len(fset - sets[b]))
                    tot_f = float(np.mean([a + c for a, c in zip(ov, mc_only)]))
                    out["exp15_input_vs_fisher_overlap_confirm"][arm] = {
                        "mean_input_vocab": float(np.mean([a + b_ for a, b_ in zip(ov, inp_only)])),
                        "mean_fisher_gt1e8": tot_f,
                        "mean_overlap": float(np.mean(ov)),
                        "overlap_pct_of_fisher": 100.0 * float(np.mean(ov)) / tot_f,
                        "mean_mc_output_only": float(np.mean(mc_only)),
                        "mean_input_only": float(np.mean(inp_only)),
                    }

    # 4. Exp 14 A1 128-token caches
    for arm in ["low0", "high0", "low1", "high1", "sweep_p050"]:
        st, _ = cache_lex_stats(D14 / "t2v_cache_A1" / f"{arm}.json")
        out["exp14_cache_128tok"][arm] = st

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"WROTE {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["hess", "lex"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exp11-a2-dir", type=Path, default=None)
    p.add_argument("--exp14-t2v-dir", type=Path, default=None)
    p.add_argument("--exp15-out-dir", type=Path, default=None)
    p.add_argument("--exp14-data-dir", type=Path, default=None)
    p.add_argument("--exp15-cand-dir", type=Path, default=None)
    args = p.parse_args()
    if args.mode == "hess":
        if not (args.exp11_a2_dir and args.exp14_t2v_dir and args.exp15_out_dir):
            p.error("--mode hess requires --exp11-a2-dir, --exp14-t2v-dir, and --exp15-out-dir")
        run_hess_mode(args.out, args.exp11_a2_dir, args.exp14_t2v_dir, args.exp15_out_dir)
    else:
        if not (args.exp14_data_dir and args.exp15_cand_dir and args.exp15_out_dir):
            p.error("--mode lex requires --exp14-data-dir, --exp15-cand-dir, and --exp15-out-dir")
        run_lex_mode(args.out, args.exp14_data_dir, args.exp15_cand_dir, args.exp15_out_dir)


if __name__ == "__main__":
    main()
