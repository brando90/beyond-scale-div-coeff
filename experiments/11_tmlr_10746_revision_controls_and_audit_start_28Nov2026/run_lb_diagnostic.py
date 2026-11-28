"""1-minute diagnostic comparing LB definitions: fixed random token vs common token (' the') vs epochs=0."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(THIS_DIR))

from diversity.lower_upper_div_bounds import _pick_single_non_eos_token_id, gen_lb_seq
from diversity.task2vec import Task2Vec
import diversity.task_similarity as task_similarity
import stats_ci


def run_cfg(name: str, tok, probe, seqs: torch.Tensor, epochs: int, seed: int = 42, n_batches: int = 10, bs: int = 512):
    embs = []
    for b in range(n_batches):
        s, e = b * bs, (b + 1) * bs
        b_ids = seqs[s:e]
        b_att = (b_ids != tok.pad_token_id).long()
        ds = {"input_ids": b_ids, "attention_mask": b_att}
        emb, _ = Task2Vec(probe, classifier_opts={"seed": seed + b, "epochs": epochs}, ignore_index=tok.pad_token_id).embed(
            ds, epochs=epochs
        )
        embs.append(emb)
    D = task_similarity.pdist(embs, distance="cosine")
    return stats_ci.summarize_distance_matrix(D, name=name, seed=seed)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    probe = AutoModelForCausalLM.from_pretrained("gpt2").to(device)

    n_b, bs = 10, 512
    random.seed(42)
    rand_tok = _pick_single_non_eos_token_id(tok)
    the_tok = tok.encode(" the")[0]

    seqs_rand = torch.stack([gen_lb_seq(tok, 128, fixed_token_id=rand_tok) for _ in range(n_b * bs)])
    seqs_the = torch.stack([gen_lb_seq(tok, 128, fixed_token_id=the_tok) for _ in range(n_b * bs)])

    out = {
        "lb_rand_tok_ep5": run_cfg("lb_rand_tok_ep5", tok, probe, seqs_rand, epochs=5),
        "lb_rand_tok_ep0": run_cfg("lb_rand_tok_ep0", tok, probe, seqs_rand, epochs=0),
        "lb_common_the_ep5": run_cfg("lb_common_the_ep5", tok, probe, seqs_the, epochs=5),
        "rand_tok_id": int(rand_tok),
        "the_tok_id": int(the_tok),
    }
    (args.out_dir / "lb_diagnostic.json").write_text(json.dumps(out, indent=2))
    print("LB_DIAGNOSTIC:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
