"""Experiment 17: GPU runner for cross-probe & weight-tying Fisher anatomy, 0-epoch frozen-probe ablation,
zero-XOR GINC grammar decomposition, and fixed-corpus batching curvature regimes.

Zero hardcoded user or cluster paths; all input/output locations are explicit CLI flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.spatial.distance import cosine as sp_cos

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
EXP11_DIR = REPO_ROOT / "experiments" / "11_tmlr_10746_revision_controls_and_audit_start_28Nov2026"
if (REPO_ROOT / "src").exists():
    sys.path.insert(0, str(REPO_ROOT / "src"))
elif (THIS_DIR.parents[1] / "src").exists():
    sys.path.insert(0, str(THIS_DIR.parents[1] / "src"))
if EXP11_DIR.exists():
    sys.path.insert(0, str(EXP11_DIR))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import Dataset
    from sklearn.decomposition import PCA
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, GPT2LMHeadModel
    from diversity.lower_upper_div_bounds import _pick_single_non_eos_token_id, gen_lb_seq, gen_ub_seq
    from diversity.task2vec import Task2Vec, _get_lm_head
except ImportError:
    # Pure-NumPy/SciPy offline matrix decomposition (`decompose_hessian_with_matrices`) works without GPU runtime deps
    pass


PROBE_SPECS = {
    "gpt2": {"hf_id": "gpt2", "untie": False, "dtype": "float32"},
    "gpt2_untied": {"hf_id": "gpt2", "untie": True, "dtype": "float32"},
    "pythia160m": {"hf_id": "EleutherAI/pythia-160m", "untie": False, "dtype": "float32"},
    "qwen25_0p5b": {"hf_id": "Qwen/Qwen2.5-0.5B", "untie": False, "dtype": "bfloat16"},
}


def sha256_bytes(arr: np.ndarray, n: int = 16) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:n]


def safe_cos_dist(u: np.ndarray, v: np.ndarray) -> float:
    if u.size == 0 or v.size == 0:
        return 0.0
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu == 0.0 and nv == 0.0:
        return 0.0
    if nu == 0.0 or nv == 0.0:
        return 1.0
    return float(sp_cos(u, v))


def jackknife_u(D: np.ndarray) -> dict:
    n = D.shape[0]
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    tot = float(D.sum())
    mu = tot / (n * (n - 1))
    rs = D.sum(axis=1)
    loo = (tot - 2.0 * rs) / ((n - 1) * (n - 2))
    se = math.sqrt(max(0.0, ((n - 1.0) / n) * float(np.sum((loo - loo.mean()) ** 2))))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "mean": float(mu),
        "se_jack": float(se),
        "ci95": [float(mu - t_crit * se), float(mu + t_crit * se)],
    }


def inspect_probe_partition(model: nn.Module) -> dict:
    """Determine exact (n_emb, n_pos, n_blk, total_filters, tied_to_head) matching Task2Vec.extract_embedding."""
    head = _get_lm_head(model)
    mods = []
    for name, module in model.named_modules():
        if module is head:
            continue
        if hasattr(module, "weight") and isinstance(getattr(module, "weight"), torch.nn.Parameter):
            mods.append((name, int(module.weight.shape[0]), bool(module.weight is head.weight)))
    assert len(mods) >= 3, f"Expected >=3 parameterized modules, got {mods}"
    emb_name, n_emb, emb_tied = mods[0]
    assert any(k in emb_name for k in ("wte", "embed_in", "embed_tokens")), f"First module {emb_name} is not token embedding!"
    if any(k in mods[1][0] for k in ("wpe", "embed_positions")):
        pos_name, n_pos, _ = mods[1]
        blk_mods = mods[2:]
    else:
        pos_name, n_pos = None, 0
        blk_mods = mods[1:]
    n_blk = sum(m[1] for m in blk_mods)
    tot = n_emb + n_pos + n_blk
    assert not any(m[2] for m in blk_mods), "Block module unexpectedly shares head weight!"
    return {
        "emb_module": emb_name,
        "pos_module": pos_name,
        "n_emb": int(n_emb),
        "n_pos": int(n_pos),
        "n_blk": int(n_blk),
        "total_filters": int(tot),
        "emb_tied_to_head": bool(emb_tied),
    }


def decompose_hessian_with_matrices(
    H: np.ndarray,
    part: dict,
    input_prefix_sets: list[set[int]] | None = None,
    input_full_sets: list[set[int]] | None = None,
) -> dict:
    n, p = H.shape
    assert p == part["total_filters"], f"H shape {H.shape} != expected {part['total_filters']}"
    n_emb = part["n_emb"]
    n_pos = part["n_pos"]
    n_blk = part["n_blk"]

    s_emb = slice(0, n_emb)
    s_pos = slice(n_emb, n_emb + n_pos)
    s_blk = slice(n_emb + n_pos, p)

    D_full = np.zeros((n, n), dtype=np.float64)
    D_emb_only = np.zeros((n, n), dtype=np.float64)
    D_pos_only = np.zeros((n, n), dtype=np.float64)
    D_blk_only = np.zeros((n, n), dtype=np.float64)

    C_emb = np.zeros((n, n), dtype=np.float64)
    C_emb_xor = np.zeros((n, n), dtype=np.float64)
    C_emb_both = np.zeros((n, n), dtype=np.float64)
    C_emb_low = np.zeros((n, n), dtype=np.float64)
    C_pos = np.zeros((n, n), dtype=np.float64)
    C_blk = np.zeros((n, n), dtype=np.float64)

    xor_cnts, both_cnts, blk_act_cnts = [], [], []
    cf_arch_vals, cf_act_vals = [], []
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
            d_sp = safe_cos_dist(u, v)
            max_identity_err = max(max_identity_err, abs(d_id - d_sp))

            D_full[i, j] = D_full[j, i] = d_sp
            D_emb_only[i, j] = D_emb_only[j, i] = safe_cos_dist(u[s_emb], v[s_emb])
            D_pos_only[i, j] = D_pos_only[j, i] = safe_cos_dist(u[s_pos], v[s_pos]) if n_pos > 0 else 0.0
            D_blk_only[i, j] = D_blk_only[j, i] = safe_cos_dist(u[s_blk], v[s_blk])

            ce = float(sq[s_emb].sum())
            cp = float(sq[s_pos].sum()) if n_pos > 0 else 0.0
            cb = float(sq[s_blk].sum())
            C_emb[i, j] = C_emb[j, i] = ce
            C_pos[i, j] = C_pos[j, i] = cp
            C_blk[i, j] = C_blk[j, i] = cb

            a0 = h0[s_emb] > 1e-8
            a1 = h1[s_emb] > 1e-8
            sq_e = sq[s_emb]
            cx = float(sq_e[a0 ^ a1].sum())
            cboth = float(sq_e[a0 & a1].sum())
            clow = float(sq_e[(~a0) & (~a1)].sum())
            C_emb_xor[i, j] = C_emb_xor[j, i] = cx
            C_emb_both[i, j] = C_emb_both[j, i] = cboth
            C_emb_low[i, j] = C_emb_low[j, i] = clow

            nx = float((a0 ^ a1).sum())
            nb = float((a0 & a1).sum())
            nb_blk = float(((h0[s_blk] > 1e-8) & (h1[s_blk] > 1e-8)).sum())
            xor_cnts.append(nx)
            both_cnts.append(nb)
            blk_act_cnts.append(nb_blk)
            cf_arch_vals.append((0.5 * nx) / max(1e-12, 0.5 * nx + 0.25 * nb + 0.25 * float(n_blk)))
            cf_act_vals.append((0.5 * nx) / max(1e-12, 0.5 * nx + 0.25 * nb + 0.25 * nb_blk))

    j_full = jackknife_u(D_full)
    j_emb = jackknife_u(D_emb_only)
    j_pos = jackknife_u(D_pos_only) if n_pos > 0 else {"mean": 0.0, "se_jack": 0.0, "ci95": [0.0, 0.0]}
    j_blk = jackknife_u(D_blk_only)

    mu_full = j_full["mean"]
    m_emb = jackknife_u(C_emb)["mean"]
    m_ex = jackknife_u(C_emb_xor)["mean"]
    m_eb = jackknife_u(C_emb_both)["mean"]
    m_el = jackknife_u(C_emb_low)["mean"]
    m_pos = jackknife_u(C_pos)["mean"] if n_pos > 0 else 0.0
    m_blk = jackknife_u(C_blk)["mean"]

    overlap_stats = None
    if input_prefix_sets is not None and input_full_sets is not None:
        in_pref_cnt, in_full_cnt, f_act_cnt = [], [], []
        ov_pref, non_in_pref, non_in_full = [], [], []
        for b in range(n):
            fset = set(np.where(H[b, s_emb] > 1e-8)[0].tolist())
            pset = input_prefix_sets[b]
            aset = input_full_sets[b]
            in_pref_cnt.append(len(pset))
            in_full_cnt.append(len(aset))
            f_act_cnt.append(len(fset))
            ov_pref.append(len(fset & pset))
            non_in_pref.append(len(fset - pset))
            non_in_full.append(len(fset - aset))
        lex_xors = [len(input_full_sets[i] ^ input_full_sets[j]) for i in range(n) for j in range(i + 1, n)]
        lex_boths = [len(input_full_sets[i] & input_full_sets[j]) for i in range(n) for j in range(i + 1, n)]
        tot_f = max(1e-12, float(np.mean(f_act_cnt)))
        overlap_stats = {
            "mean_input_prefix_vocab": float(np.mean(in_pref_cnt)),
            "mean_input_full_vocab": float(np.mean(in_full_cnt)),
            "mean_fisher_active_emb_gt1e8": float(np.mean(f_act_cnt)),
            "mean_overlap_with_prefix": float(np.mean(ov_pref)),
            "pct_fisher_in_input_prefix": 100.0 * float(np.mean(ov_pref)) / tot_f,
            "mean_non_input_prefix_active_rows": float(np.mean(non_in_pref)),
            "max_non_input_prefix_active_rows": int(max(non_in_pref)),
            "mean_non_input_full_active_rows": float(np.mean(non_in_full)),
            "max_non_input_full_active_rows": int(max(non_in_full)),
            "input_full_xor_mean": float(np.mean(lex_xors)),
            "input_full_both_mean": float(np.mean(lex_boths)),
        }

    return {
        "n_batches": int(n),
        "n_pairs": int(n * (n - 1) // 2),
        "partition": part,
        "hess_sha256_16": sha256_bytes(H),
        "max_identity_err": float(max_identity_err),
        "full": j_full,
        "emb_only": j_emb,
        "pos_only": j_pos,
        "blocks_only": j_blk,
        "additive_contrib": {
            "emb": m_emb,
            "emb_xor": m_ex,
            "emb_both": m_eb,
            "emb_below_1e8": m_el,
            "pos": m_pos,
            "blocks": m_blk,
            "emb_pct": 100.0 * m_emb / max(1e-15, mu_full),
            "emb_xor_pct": 100.0 * m_ex / max(1e-15, mu_full),
            "emb_both_pct": 100.0 * m_eb / max(1e-15, mu_full),
            "emb_below_1e8_pct": 100.0 * m_el / max(1e-15, mu_full),
            "pos_pct": 100.0 * m_pos / max(1e-15, mu_full),
            "blocks_pct": 100.0 * m_blk / max(1e-15, mu_full),
        },
        "support_stats": {
            "emb_active_per_batch": float((H[:, s_emb] > 1e-8).sum(axis=1).mean()),
            "emb_xor_mean": float(np.mean(xor_cnts)),
            "emb_both_mean": float(np.mean(both_cnts)),
            "blk_both_active_mean": float(np.mean(blk_act_cnts)),
            "closed_form_xor_arch": float(np.mean(cf_arch_vals)),
            "closed_form_xor_act": float(np.mean(cf_act_vals)),
        },
        "input_overlap": overlap_stats,
        "matrices": {
            "D_full": np.round(D_full, 10).tolist(),
            "D_emb_only": np.round(D_emb_only, 10).tolist(),
            "D_blk_only": np.round(D_blk_only, 10).tolist(),
            "C_emb": np.round(C_emb, 10).tolist(),
            "C_emb_xor": np.round(C_emb_xor, 10).tolist(),
            "C_emb_both": np.round(C_emb_both, 10).tolist(),
            "C_pos": np.round(C_pos, 10).tolist(),
            "C_blk": np.round(C_blk, 10).tolist(),
        },
    }


def build_input_token_sets(ids_b: torch.Tensor, attn_b: torch.Tensor) -> tuple[set[int], set[int]]:
    """Return (prefix_nonpad_tokens_with_valid_target, all_nonpad_tokens) for a single batch."""
    ids_np = ids_b.cpu().numpy()
    attn_np = attn_b.cpu().numpy()
    full_toks = set(ids_np[attn_np == 1].tolist())
    # In aligned causal LM loss, logits[:, :-1] predicts targets[:, 1:] masked where attn[:, 1:] == 0.
    # Any position t <= last valid target index in a sequence can receive attention gradient.
    pref_toks: set[int] = set()
    for row_ids, row_attn in zip(ids_np, attn_np):
        valid_tgt = np.where(row_attn[1:] == 1)[0]
        if valid_tgt.size > 0:
            last_t = int(valid_tgt[-1])
            pref_toks.update(row_ids[: last_t + 1][row_attn[: last_t + 1] == 1].tolist())
    return pref_toks, full_toks


def load_probe(probe_tag: str, device: torch.device) -> tuple[nn.Module, AutoTokenizer, dict]:
    spec = PROBE_SPECS[probe_tag]
    hf_id = spec["hf_id"]
    torch_dtype = torch.bfloat16 if spec["dtype"] == "bfloat16" else torch.float32
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    probe = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch_dtype)
    if getattr(probe.config, "pad_token_id", None) is None:
        probe.config.pad_token_id = tok.pad_token_id
    if spec["untie"]:
        probe.config.tie_word_embeddings = False
        probe.lm_head.weight = nn.Parameter(probe.transformer.wte.weight.detach().clone())
        assert probe.lm_head.weight is not probe.transformer.wte.weight
    probe = probe.to(device)
    part = inspect_probe_partition(probe)
    if spec["untie"] or probe_tag == "pythia160m":
        assert not part["emb_tied_to_head"], f"Expected untied embeddings on {probe_tag}"
    else:
        assert part["emb_tied_to_head"], f"Expected tied embeddings on {probe_tag}"
    return probe, tok, part


def extract_batches_hessian(
    probe: nn.Module,
    part: dict,
    ids_all: torch.Tensor,
    attn_all: torch.Tensor,
    num_batches: int,
    batch_size: int,
    epochs: int,
    seed: int,
    pad_token_id: int,
    micro_bs: int = 8,
) -> tuple[np.ndarray, dict, list[float]]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    hess_rows = []
    losses = []
    t_ft_total = 0.0
    t_fim_total = 0.0

    for b in range(num_batches):
        s, e = b * batch_size, (b + 1) * batch_size
        ds_b = Dataset.from_dict({"input_ids": ids_all[s:e], "attention_mask": attn_all[s:e]}).with_format("torch")
        t2v = Task2Vec(
            probe,
            classifier_opts={"seed": int(seed + b), "epochs": int(epochs), "skip_head_finetune": (epochs == 0)},
            loader_opts={"batch_size": micro_bs, "num_workers": 0},
            ignore_index=pad_token_id,
        )
        if not part["emb_tied_to_head"]:
            head_copy = _get_lm_head(t2v.model)
            first_emb = next(
                mod for _, mod in t2v.model.named_modules()
                if mod is not head_copy and hasattr(mod, "weight") and isinstance(mod.weight, torch.nn.Parameter)
            )
            assert head_copy.weight is not first_emb.weight, "deepcopy unexpectedly re-tied weights!"

        s_seed = int(seed + b)
        torch.manual_seed(s_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s_seed)

        t_a = time.time()
        if epochs > 0:
            loss = t2v._finetune_classifier(ds_b, loader_opts=t2v.loader_opts, classifier_opts=t2v.classifier_opts, epochs=epochs)
            if not part["emb_tied_to_head"]:
                assert not torch.equal(head_copy.weight.data, first_emb.weight.data), "Untied head did not diverge from frozen emb!"
        else:
            loss = None
        t_ft_total += time.time() - t_a

        t_b = time.time()
        t2v.compute_fisher(ds_b)
        emb = t2v.extract_embedding(t2v.model)
        t_fim_total += time.time() - t_b

        hess_rows.append(emb.hessian.astype(np.float32))
        if loss is not None:
            losses.append(float(loss))

    H = np.vstack(hess_rows)
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    timing = {
        "head_ft_sec": float(t_ft_total),
        "mc_fisher_sec": float(t_fim_total),
        "peak_vram_mb": peak_mb,
    }
    return H, timing, losses


def run_probe_corpus_mode(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_hess_dir:
        args.raw_hess_dir.mkdir(parents=True, exist_ok=True)

    probe, tok, part = load_probe(args.probe, device)
    spec = PROBE_SPECS[args.probe]

    for corpus in args.corpora:
        payload = json.loads((args.cache_dir / f"{corpus}.json").read_text())
        texts = payload["texts"]
        bs = int(payload["batch_size"])
        n_batches = min(int(payload["num_batches"]), int(args.max_batches))
        if corpus in ("lb", "ub"):
            n_batches = min(n_batches, 15)
        n_total = n_batches * bs

        t_tok0 = time.time()
        if corpus in ("lb", "ub"):
            random.seed(args.seed)
            if corpus == "lb":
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
        t_tok = time.time() - t_tok0

        pref_sets, full_sets = [], []
        for b in range(n_batches):
            ps, fs = build_input_token_sets(ids_all[b * bs : (b + 1) * bs], attn_all[b * bs : (b + 1) * bs])
            pref_sets.append(ps)
            full_sets.append(fs)

        for epochs in args.epochs_list:
            out_file = args.out_dir / f"{args.probe}__{corpus}__ep{epochs}__n{n_batches}.json"
            if out_file.exists() and not args.overwrite:
                print(f"[SKIP] {out_file.name} already exists", flush=True)
                continue

            H, timing, losses = extract_batches_hessian(
                probe=probe,
                part=part,
                ids_all=ids_all,
                attn_all=attn_all,
                num_batches=n_batches,
                batch_size=bs,
                epochs=epochs,
                seed=args.seed,
                pad_token_id=tok.pad_token_id,
                micro_bs=args.micro_bs,
            )
            if args.raw_hess_dir:
                np.save(args.raw_hess_dir / f"{args.probe}__{corpus}__ep{epochs}__n{n_batches}_hess.npy", H)

            t_p0 = time.time()
            dec = decompose_hessian_with_matrices(H, part, pref_sets, full_sets)
            t_pdist = time.time() - t_p0

            timing_full = {
                "tokenize_sec": float(t_tok),
                **timing,
                "decompose_pdist_sec": float(t_pdist),
                "total_sec": float(t_tok + timing["head_ft_sec"] + timing["mc_fisher_sec"] + t_pdist),
            }
            rec = {
                "mode": "probe_corpus",
                "probe_tag": args.probe,
                "hf_id": spec["hf_id"],
                "dtype": spec["dtype"],
                "corpus": corpus,
                "epochs": int(epochs),
                "seed": int(args.seed),
                "batch_size": int(bs),
                "micro_bs": int(args.micro_bs),
                "final_head_loss_mean": float(np.mean(losses)) if losses else None,
                "timing": timing_full,
                **dec,
            }
            out_file.write_text(json.dumps(rec, indent=2))
            print(
                f"[DONE {args.probe} | {corpus} | ep={epochs} | N={n_batches}] "
                f"full={dec['full']['mean']:.5f} emb%={dec['additive_contrib']['emb_pct']:.2f}% "
                f"blk_only={dec['blocks_only']['mean']:.5f} time={timing_full['total_sec']:.1f}s",
                flush=True,
            )

            # If N=20 (e.g. gpt2 across 11 real corpora), also export the exact N=15 prefix slice for 4-probe Arm-A parity
            if n_batches > 15:
                out_15 = args.out_dir / f"{args.probe}__{corpus}__ep{epochs}__n15.json"
                dec15 = decompose_hessian_with_matrices(H[:15], part, pref_sets[:15], full_sets[:15])
                rec15 = {
                    **rec,
                    "sliced_from_n20": True,
                    **dec15,
                }
                out_15.write_text(json.dumps(rec15, indent=2))


def encode_minilm_mean_pool(texts: list[str], device: torch.device, batch_size: int = 256) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(device).eval()
    embs = []
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            enc = tok(texts[s : s + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(pooled, p=2, dim=-1).cpu().numpy()
            embs.append(pooled)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(embs)


def run_batching_mode(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_hess_dir:
        args.raw_hess_dir.mkdir(parents=True, exist_ok=True)

    num_batches = int(args.max_batches)
    bs = 512
    half_n = (num_batches * bs) // 2
    u_texts = json.loads((args.cache_dir / "uspto.json").read_text())["texts"][:half_n]
    p_texts = json.loads((args.cache_dir / "pubmed.json").read_text())["texts"][:half_n]
    all_texts = u_texts + p_texts
    all_sources = ["uspto"] * half_n + ["pubmed"] * half_n
    n_total = len(all_texts)

    probe, tok, part = load_probe("gpt2", device)
    lens = [len(tok.encode(t, truncation=False)) for t in all_texts]
    minilm_emb = encode_minilm_mean_pool(all_texts, device=device, batch_size=256)
    pc1 = PCA(n_components=1, random_state=args.seed).fit_transform(minilm_emb).ravel()

    rng = random.Random(args.seed + 101)
    idx_uniform = list(range(n_total))
    rng.shuffle(idx_uniform)
    perms = {
        "uniform_interleaved": idx_uniform,
        "source_homogeneous": list(range(n_total)),
        "length_sorted": sorted(range(n_total), key=lambda i: lens[i]),
        "semantic_clustered": sorted(range(n_total), key=lambda i: pc1[i]),
    }

    for cname in args.conditions:
        out_file = args.out_dir / f"batching__{cname}__ep5__n{num_batches}.json"
        if out_file.exists() and not args.overwrite:
            print(f"[SKIP] {out_file.name} exists", flush=True)
            continue
        perm = perms[cname]
        ord_texts = [all_texts[i] for i in perm]
        ord_srcs = [all_sources[i] for i in perm]
        enc = tok(ord_texts, padding="max_length", max_length=128, truncation=True, return_tensors="pt")
        ids_all, attn_all = enc["input_ids"], enc["attention_mask"]

        pref_sets, full_sets, uspto_fracs = [], [], []
        for b in range(num_batches):
            ps, fs = build_input_token_sets(ids_all[b * bs : (b + 1) * bs], attn_all[b * bs : (b + 1) * bs])
            pref_sets.append(ps)
            full_sets.append(fs)
            srcs_b = ord_srcs[b * bs : (b + 1) * bs]
            uspto_fracs.append(sum(1 for x in srcs_b if x == "uspto") / float(bs))

        H, timing, losses = extract_batches_hessian(
            probe=probe,
            part=part,
            ids_all=ids_all,
            attn_all=attn_all,
            num_batches=num_batches,
            batch_size=bs,
            epochs=5,
            seed=args.seed,
            pad_token_id=tok.pad_token_id,
            micro_bs=args.micro_bs,
        )
        if args.raw_hess_dir:
            np.save(args.raw_hess_dir / f"batching__{cname}__ep5__n{num_batches}_hess.npy", H)

        dec = decompose_hessian_with_matrices(H, part, pref_sets, full_sets)
        rec = {
            "mode": "batching",
            "condition": cname,
            "probe_tag": "gpt2",
            "epochs": 5,
            "seed": int(args.seed),
            "batch_size": bs,
            "uspto_frac_per_batch": uspto_fracs,
            "final_head_loss_mean": float(np.mean(losses)) if losses else None,
            "timing": timing,
            **dec,
        }
        out_file.write_text(json.dumps(rec, indent=2))
        print(
            f"[DONE batching | {cname}] full={dec['full']['mean']:.5f} "
            f"emb%={dec['additive_contrib']['emb_pct']:.2f}% blk_only={dec['blocks_only']['mean']:.5f}",
            flush=True,
        )


def _ginc_softmax(x: np.ndarray, temp: float = 1.0, axis: int | None = None) -> np.ndarray:
    z = x / temp
    z = z - np.max(z, axis=axis, keepdims=True if axis is not None else False)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True if axis is not None else False)


def _transmat_block(rng: np.random.Generator, n: int, temp: float = 0.1) -> np.ndarray:
    mixing = _ginc_softmax(rng.random(n) - 0.5, temp=temp)[:, None, None]
    perms = np.array([np.eye(n)[rng.permutation(n)] for _ in range(n)])
    return np.sum(mixing * perms, axis=0)


def make_ginc_concept(
    rng: np.random.Generator,
    n_values: int = 10,
    n_slots: int = 10,
    n_symbols: int = 50,
    all_values: np.ndarray | None = None,
    slot_transmat_base: np.ndarray | None = None,
    val_transmat_base: np.ndarray | None = None,
    trans_temp: float = 0.1,
    start_temp: float = 10.0,
    vic: float = 0.9,
):
    n_comp = n_values * n_slots
    startprob = _ginc_softmax(rng.random(n_comp) - 0.5, temp=start_temp)
    slot_tm = slot_transmat_base if slot_transmat_base is not None else _transmat_block(rng, n_slots, temp=trans_temp)
    if val_transmat_base is not None:
        val_tm = val_transmat_base
    else:
        vt = _transmat_block(rng, n_values, temp=trans_temp)
        val_tm = (1.0 - vic) * vt + vic * np.eye(n_values)
    transmat = np.kron(val_tm, slot_tm)
    transmat = transmat / transmat.sum(axis=1, keepdims=True)
    if all_values is None:
        all_values = rng.integers(0, n_symbols, size=(n_values, n_slots))
    return startprob, transmat, all_values


def sample_hmm_doc_grouped(
    rng: np.random.Generator,
    concepts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    weights: np.ndarray,
    num_seqs: int,
    seq_len: int = 128,
    tokens_per_doc: int = 10240,
    n_slots: int = 10,
) -> np.ndarray:
    """Sample single-concept long documents (matching main_ginc.py) chunked sequentially into blocks."""
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    total_tokens = num_seqs * seq_len
    n_docs = (total_tokens + tokens_per_doc - 1) // tokens_per_doc
    chosen_k = rng.choice(len(concepts), size=n_docs, p=weights)
    doc_seqs = []
    for k in chosen_k:
        startprob, transmat, all_values = concepts[int(k)]
        n_comp = len(startprob)
        cdfs = np.cumsum(transmat, axis=1)
        state = int(rng.choice(n_comp, p=startprob))
        buf = np.empty(tokens_per_doc, dtype=np.int64)
        for t in range(tokens_per_doc):
            buf[t] = int(all_values[state // n_slots, state % n_slots])
            u = rng.random()
            state = int(np.searchsorted(cdfs[state], u, side="right"))
            if state >= n_comp:
                state = n_comp - 1
        doc_seqs.append(buf)
    flat = np.concatenate(doc_seqs)[:total_tokens]
    return flat.reshape(num_seqs, seq_len)


def run_ginc_mode(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_hess_dir:
        args.raw_hess_dir.mkdir(parents=True, exist_ok=True)

    n_values, n_slots, n_symbols = 10, 10, 50
    num_batches, bs, seq_len = 15, 128, 128
    probe = GPT2LMHeadModel.from_pretrained("gpt2")
    probe.resize_token_embeddings(n_symbols + 1)
    probe = probe.to(device)
    part = inspect_probe_partition(probe)

    master_rng = np.random.default_rng(args.seed)
    all_values = master_rng.integers(0, n_symbols, size=(n_values, n_slots))
    val_tm_shared = (1.0 - 0.9) * _transmat_block(master_rng, n_values, 0.1) + 0.9 * np.eye(n_values)
    distinct_hmms = [
        make_ginc_concept(master_rng, n_values, n_slots, n_symbols, all_values=all_values, val_transmat_base=val_tm_shared)
        for _ in range(20)
    ]

    n_seq = num_batches * bs
    conditions = []
    for K in [1, 2, 5, 10, 20]:
        rng = np.random.default_rng(args.seed + 1000 + K)
        ids_np = sample_hmm_doc_grouped(rng, distinct_hmms[:K], np.ones(K) / K, n_seq, seq_len, 10240, 10)
        conditions.append((f"variety_K{K}", "variety", float(K), ids_np))
    for K in [1, 2, 5, 10, 20]:
        rng = np.random.default_rng(args.seed + 2000 + K)
        ids_np = sample_hmm_doc_grouped(rng, [distinct_hmms[0]] * K, np.ones(K) / K, n_seq, seq_len, 10240, 10)
        conditions.append((f"dup_K{K}", "duplication", float(K), ids_np))
    sp0, tm0, av0 = distinct_hmms[0]
    for eps in [0.0, 0.25, 0.5, 1.0]:
        rng = np.random.default_rng(args.seed + 3000 + int(eps * 100))
        pert_hmms = []
        for k in range(5):
            spk, tmk, _ = distinct_hmms[k]
            sp_mix = (1.0 - eps) * sp0 + eps * spk
            tm_mix = (1.0 - eps) * tm0 + eps * tmk
            pert_hmms.append((sp_mix / sp_mix.sum(), tm_mix / tm_mix.sum(axis=1, keepdims=True), av0))
        ids_np = sample_hmm_doc_grouped(rng, pert_hmms, np.ones(5) / 5, n_seq, seq_len, 10240, 10)
        conditions.append((f"disparity_eps{eps}", "disparity", float(eps), ids_np))
    for p_w in [0.5, 0.85, 0.99]:
        rng = np.random.default_rng(args.seed + 4000 + int(p_w * 100))
        ids_np = sample_hmm_doc_grouped(rng, distinct_hmms[:2], np.array([p_w, 1.0 - p_w]), n_seq, seq_len, 10240, 10)
        conditions.append((f"balance_p{p_w}", "balance", float(p_w), ids_np))

    for label, sweep, param_val, ids_np in conditions:
        if args.ginc_labels and label not in args.ginc_labels:
            continue
        out_file = args.out_dir / f"ginc__{label}__ep5__n{num_batches}.json"
        if out_file.exists() and not args.overwrite:
            print(f"[SKIP] {out_file.name} exists", flush=True)
            continue
        ids_all = torch.from_numpy(ids_np).long()
        attn_all = torch.ones_like(ids_all)
        pref_sets, full_sets = [], []
        for b in range(num_batches):
            ps, fs = build_input_token_sets(ids_all[b * bs : (b + 1) * bs], attn_all[b * bs : (b + 1) * bs])
            pref_sets.append(ps)
            full_sets.append(fs)

        H, timing, losses = extract_batches_hessian(
            probe=probe,
            part=part,
            ids_all=ids_all,
            attn_all=attn_all,
            num_batches=num_batches,
            batch_size=bs,
            epochs=5,
            seed=args.seed,
            pad_token_id=n_symbols,
            micro_bs=args.micro_bs,
        )
        if args.raw_hess_dir:
            np.save(args.raw_hess_dir / f"ginc__{label}__ep5__n{num_batches}_hess.npy", H)

        dec = decompose_hessian_with_matrices(H, part, pref_sets, full_sets)
        rec = {
            "mode": "ginc",
            "label": label,
            "sweep": sweep,
            "param": param_val,
            "probe_tag": "gpt2_ginc51",
            "epochs": 5,
            "seed": int(args.seed),
            "batch_size": bs,
            "final_head_loss_mean": float(np.mean(losses)) if losses else None,
            "timing": timing,
            **dec,
        }
        out_file.write_text(json.dumps(rec, indent=2))
        print(
            f"[DONE GINC | {label}] full={dec['full']['mean']:.5f} "
            f"emb%={dec['additive_contrib']['emb_pct']:.2f}% blk%={dec['additive_contrib']['blocks_pct']:.2f}% "
            f"blk_only={dec['blocks_only']['mean']:.5f} in_xor={dec['input_overlap']['input_full_xor_mean']:.2f}",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["probe_corpus", "batching", "ginc"], required=True)
    p.add_argument("--cache_dir", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--raw_hess_dir", type=Path, default=None)
    p.add_argument("--probe", choices=list(PROBE_SPECS.keys()), default="gpt2")
    p.add_argument("--corpora", nargs="+", default=[])
    p.add_argument("--epochs_list", type=int, nargs="+", default=[5, 0])
    p.add_argument("--conditions", nargs="+", default=["uniform_interleaved", "source_homogeneous", "length_sorted", "semantic_clustered"])
    p.add_argument("--ginc_labels", nargs="*", default=None)
    p.add_argument("--max_batches", type=int, default=15)
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.mode == "probe_corpus":
        if not args.cache_dir or not args.corpora:
            p.error("--mode probe_corpus requires --cache_dir and --corpora")
        run_probe_corpus_mode(args)
    elif args.mode == "batching":
        if not args.cache_dir:
            p.error("--mode batching requires --cache_dir")
        run_batching_mode(args)
    else:
        run_ginc_mode(args)


if __name__ == "__main__":
    main()
