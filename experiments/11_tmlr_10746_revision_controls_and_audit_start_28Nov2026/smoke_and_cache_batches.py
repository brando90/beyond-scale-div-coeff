"""Smoke test + deterministic caching of disjoint text batches across core & modern corpora.

Saves JSONL text batches (exact same disjoint documents across all baselines & probes)
plus synthetic LB/UB token-id batches in a single local cache dir so downstream A2/A3/A5 scripts
share 100% matched data with zero streaming drift or network flakiness.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from diversity.lower_upper_div_bounds import _pick_single_non_eos_token_id, gen_lb_seq, gen_ub_seq
from diversity.pile_subset_urls import urls_pubmed, urls_uspto

# Verified streaming HuggingFace dataset specs (never downloads full multi-GB corpora).
CORPUS_SPECS = {
    "uspto": [("parquet_shards", urls_uspto, "train", "text")],
    "pubmed": [("parquet_shards", urls_pubmed, "train", "text")],
    "wikitext103": [("hf", "Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text")],
    "openwebtext": [("hf", "Skylion007/openwebtext", None, "train", "text")],
    "c4": [("hf", "allenai/c4", "en", "train", "text")],
    "the_pile": [("hf", "monology/pile-uncopyrighted", None, "train", "text")],
    "fineweb": [("hf", "HuggingFaceFW/fineweb", "sample-10BT", "train", "text")],
    "fineweb_edu": [("hf", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text")],
    "dolma": [("hf", "allenai/dolmino-mix-1124", "default", "train", "text")],
    "slimpajama": [
        ("hf", "DKYoon/SlimPajama-6B", None, "train", "text"),
        ("hf", "gair-prox/SlimPajama-6B", None, "train", "text"),
        ("hf", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
    ],
}


def _stream_parquet_shards(urls: list[str], text_col: str, seed: int):
    rng = random.Random(seed)
    shards = list(urls)
    rng.shuffle(shards)
    for url in shards:
        try:
            ds = load_dataset("parquet", data_files={"train": [url]}, split="train", streaming=True)
            for row in ds:
                yield row
        except Exception as exc:
            print(f"[WARN] Parquet shard failed ({url}): {exc}", flush=True)


def _open_stream(spec_list, total_docs: int, seed: int):
    last_err = None
    for spec in spec_list:
        kind = spec[0]
        if kind == "parquet_shards":
            _, urls, split, text_col = spec
            try:
                it = _stream_parquet_shards(urls, text_col=text_col, seed=seed)
                first = next(it)
                def _gen():
                    yield first
                    yield from it
                return ("EleutherAI/pile-parquet", urls[0], split, text_col, True), _gen(), True
            except Exception as exc:
                last_err = f"parquet_shards: {exc}"
                print(f"[WARN] Dataset spec failed ({last_err})", flush=True)
            continue

        _, path, name, split, text_col = spec
        try:
            kwargs = {"split": split, "streaming": True}
            ds = load_dataset(path, name, **kwargs) if name is not None else load_dataset(path, **kwargs)
            ds_s = ds.shuffle(buffer_size=min(250_000, max(5_000, total_docs * 2)), seed=seed)
            it = iter(ds_s)
            first = next(it)
            if text_col not in first:
                for k, v in first.items():
                    if isinstance(v, str):
                        text_col = k
                        break
            def _gen_hf():
                yield first
                yield from it
            return (path, name, split, text_col, False), _gen_hf(), False
        except Exception as exc:
            last_err = f"{path}/{name}: {exc}"
            print(f"[WARN] Dataset spec failed ({last_err})", flush=True)
    raise RuntimeError(f"All dataset specs failed: {last_err}")


def fetch_shuffled_docs(corpus: str, total_docs: int, seed: int = 42, buffer_size: int = 250_000, min_chars: int = 20):
    spec, raw_iter, is_parquet_shards = _open_stream(CORPUS_SPECS[corpus], total_docs=total_docs, seed=seed)
    path, name, split, text_col, _ = spec
    print(f"[{corpus}] loaded {path} ({name}) col={text_col}", flush=True)
    pool = []
    seen_hashes = set()
    pool_target = total_docs * 2 if is_parquet_shards else total_docs
    attempts = 0
    max_attempts = total_docs * 12
    for row in raw_iter:
        attempts += 1
        txt = row.get(text_col, "")
        if not isinstance(txt, str):
            continue
        txt_s = txt.strip()
        if len(txt_s) < min_chars:
            continue
        h = hash(txt_s[:256])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        pool.append(txt_s)
        if len(pool) >= pool_target or attempts >= max_attempts:
            break
    if is_parquet_shards:
        rng = random.Random(seed)
        rng.shuffle(pool)
    docs = pool[:total_docs]
    if len(docs) < total_docs:
        raise RuntimeError(f"[{corpus}] collected only {len(docs)} < {total_docs} valid non-empty docs")
    return docs, {"hf_path": path, "hf_name": name, "split": split, "text_col": text_col, "n_docs": len(docs)}


def save_synthetic_lb_ub(out_dir: Path, num_batches: int, batch_size: int, max_len: int, seed: int = 42):
    tok = AutoTokenizer.from_pretrained("gpt2")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    random.seed(seed)
    n_seq = num_batches * batch_size
    fixed_lb_tok = _pick_single_non_eos_token_id(tok)
    lb_texts, ub_texts = [], []
    lb_ids, ub_ids = [], []
    for _ in range(n_seq):
        l_t = gen_lb_seq(tok, max_length=max_len, fixed_token_id=fixed_lb_tok)
        u_t = gen_ub_seq(tok, max_length=max_len)
        lb_ids.append(l_t.tolist())
        ub_ids.append(u_t.tolist())
        lb_texts.append(tok.decode(l_t, skip_special_tokens=True))
        ub_texts.append(tok.decode(u_t, skip_special_tokens=True))
    with open(out_dir / "lb.json", "w") as f:
        json.dump({"corpus": "lb", "num_batches": num_batches, "batch_size": batch_size, "max_len": max_len, "input_ids": lb_ids, "texts": lb_texts}, f)
    with open(out_dir / "ub.json", "w") as f:
        json.dump({"corpus": "ub", "num_batches": num_batches, "batch_size": batch_size, "max_len": max_len, "input_ids": ub_ids, "texts": ub_texts}, f)
    print(f"[lb/ub] cached {n_seq} synthetic sequences each ({num_batches} x {batch_size})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--num_batches", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--buffer_size", type=int, default=100_000)
    p.add_argument("--corpora", nargs="+", default=list(CORPUS_SPECS.keys()))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    t0 = time.time()
    n_docs = args.num_batches * args.batch_size
    for c in args.corpora:
        docs_path = args.out_dir / f"{c}.json"
        if docs_path.exists():
            payload = json.loads(docs_path.read_text())
            meta[c] = payload.get("meta", {})
            print(f"[{c}] already cached at {docs_path}", flush=True)
            continue
        docs, m = fetch_shuffled_docs(c, n_docs, seed=args.seed, buffer_size=args.buffer_size)
        with open(docs_path, "w") as f:
            json.dump({"corpus": c, "num_batches": args.num_batches, "batch_size": args.batch_size, "seed": args.seed, "meta": m, "texts": docs}, f)
        meta[c] = m
        print(f"[{c}] saved {len(docs)} disjoint docs ({time.time() - t0:.1f}s)", flush=True)

    if (args.out_dir / "uspto.json").exists() and (args.out_dir / "pubmed.json").exists():
        mix_path = args.out_dir / "uspto_pubmed_mix.json"
        if not mix_path.exists():
            u_docs = json.loads((args.out_dir / "uspto.json").read_text())["texts"][: n_docs // 2]
            p_docs = json.loads((args.out_dir / "pubmed.json").read_text())["texts"][: n_docs // 2]
            combined = u_docs + p_docs
            rng = random.Random(args.seed + 7)
            rng.shuffle(combined)
            with open(mix_path, "w") as f:
                json.dump({"corpus": "uspto_pubmed_mix", "num_batches": args.num_batches, "batch_size": args.batch_size, "seed": args.seed, "meta": {"source": "50/50 interleaved uspto + pubmed"}, "texts": combined[:n_docs]}, f)
            print(f"[uspto_pubmed_mix] cached {len(combined[:n_docs])} interleaved docs", flush=True)

    if not (args.out_dir / "lb.json").exists() or not (args.out_dir / "ub.json").exists():
        save_synthetic_lb_ub(args.out_dir, args.num_batches, args.batch_size, args.max_len, seed=args.seed)

    with open(args.out_dir / "cache_manifest.json", "w") as f:
        json.dump({"num_batches": args.num_batches, "batch_size": args.batch_size, "seed": args.seed, "corpora_meta": meta}, f, indent=2)
    print(f"All caches ready in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
