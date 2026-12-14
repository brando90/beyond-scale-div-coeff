"""Exp 14 data prep: tokenize USPTO + PubMed (Pile parquet shards), held-out pools, eval sets, Task2Vec caches."""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

P = argparse.ArgumentParser()
P.add_argument("--out", type=Path, required=True)
P.add_argument("--train_tokens", type=int, default=60_000_000)
P.add_argument("--val_tokens", type=int, default=1_000_000)
P.add_argument("--t2v_docs", type=int, default=10240)  # 20 batches x 512
P.add_argument("--eval_tokens", type=int, default=2_000_000)
P.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
P.add_argument("--seed", type=int, default=0)
a = P.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "t2v_cache").mkdir(exist_ok=True)
tok = AutoTokenizer.from_pretrained("gpt2")
EOT = tok.eos_token_id
BASE = "https://huggingface.co/datasets/EleutherAI/pile/resolve/refs%2Fconvert%2Fparquet/{}/partial/train/{:04d}.parquet"

def stream(name):
    for i in range(10):
        ds = load_dataset("parquet", data_files={"train": [BASE.format(name, i)]}, split="train", streaming=True)
        for ex in ds:
            t = ex.get("text")
            if t and len(t.strip()) > 0:
                yield t

def write_bin(ids, path):
    arr = np.array(ids, dtype=np.uint16); arr.tofile(path); return len(arr)

meta = {}
for name in ["uspto", "pubmed"]:
    it = stream(name)
    # 1) Task2Vec held-out doc pool first (disjoint from training/val)
    t2v = [next(it) for _ in range(a.t2v_docs)]
    # 2) in-domain val tokens
    val = []
    while len(val) < a.val_tokens:
        val.extend(tok(next(it))["input_ids"] + [EOT])
    # 3) train tokens
    tr = []; ndoc = 0
    while len(tr) < a.train_tokens:
        tr.extend(tok(next(it))["input_ids"] + [EOT]); ndoc += 1
        if ndoc % 20000 == 0: print(name, ndoc, len(tr), flush=True)
    meta[name] = {"t2v_docs": len(t2v), "val_tokens": write_bin(val[: a.val_tokens], a.out / f"{name}_val.bin"),
                  "train_tokens": write_bin(tr[: a.train_tokens], a.out / f"{name}_train.bin"), "train_docs": ndoc}
    json.dump({"texts": t2v}, open(a.out / f"pool_{name}.json", "w"))
    print(name, meta[name], flush=True)

# held-out evals (never trained on by any arm)
def eval_set(texts, path):
    ids = []
    for t in texts:
        if t and t.strip():
            ids.extend(tok(t)["input_ids"] + [EOT])
            if len(ids) >= a.eval_tokens: break
    return write_bin(ids[: a.eval_tokens], path)
c4 = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"}, split="validation", streaming=True)
meta["c4_val"] = eval_set((e["text"] for e in c4), a.out / "c4_val.bin")
wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
meta["wikitext103_val"] = eval_set((e["text"] for e in wt), a.out / "wikitext103_val.bin")

# Task2Vec caches per arm: round(p*N) pubmed docs + rest uspto, shuffled (seed fixed)
pu = json.load(open(a.out / "pool_uspto.json"))["texts"]; pp = json.load(open(a.out / "pool_pubmed.json"))["texts"]
for p in a.fractions:
    k = int(round(p * a.t2v_docs)); docs = pp[:k] + pu[: a.t2v_docs - k]
    random.Random(a.seed).shuffle(docs)
    name = f"mix_p{int(round(p*100)):03d}"
    json.dump({"corpus": name, "num_batches": 20, "batch_size": 512, "seed": a.seed,
               "meta": {"source": f"{k} pubmed + {a.t2v_docs-k} uspto held-out docs, shuffled"}, "texts": docs},
              open(a.out / "t2v_cache" / f"{name}.json", "w"))
json.dump(meta, open(a.out / "data_meta.json", "w"), indent=1)
print("DATA_READY", json.dumps(meta), flush=True)
