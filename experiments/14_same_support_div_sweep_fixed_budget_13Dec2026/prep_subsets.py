"""Exp 14 amendment A1: build fixed-p=0.5 diversity-manipulation subsets + token-window Task2Vec caches.
LOW_d : per domain, docs from randomly drawn k-means clusters (k=16; TF-IDF over GPT-2 token ids -> SVD-100), 2 clusters
        (more added in random order if <UNIQ tokens), truncated to UNIQ tokens.
HIGH_d: per domain, random docs from all clusters, truncated to UNIQ tokens. d in {0,1} = draw seed.
Task2Vec caches: 10,240 decoded 512-token windows sampled from each arm's training stream (same sampler as train_eval.py)."""
import json, sys
from pathlib import Path
import numpy as np, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoTokenizer
import os
D = Path(sys.argv[1]); K, NCL, CTX = 16, 2, 512
UNIQ = int(os.environ.get("A1_UNIQ", 7_500_000)); NWIN = int(os.environ.get("A1_NWIN", 10240))
EOT = 50256; tok = AutoTokenizer.from_pretrained("gpt2"); meta = {}
def docs_of(arr):
    cut = np.where(arr == EOT)[0] + 1; s = np.concatenate([[0], cut[:-1]]); return list(zip(s, cut))
sub_dir = D / "subsets"; sub_dir.mkdir(exist_ok=True); (D / "t2v_cache_A1").mkdir(exist_ok=True)
for dom in ["uspto", "pubmed"]:
    arr = np.fromfile(D / f"{dom}_train.bin", dtype=np.uint16); docs = docs_of(arr)
    rows = np.concatenate([np.full(e - s, i) for i, (s, e) in enumerate(docs)]); cols = arr[: docs[-1][1]].astype(np.int64)
    X = sp.csr_matrix((np.ones_like(rows, dtype=np.float32), (rows, cols)), shape=(len(docs), 50257)); X.sum_duplicates()
    Z = TruncatedSVD(100, random_state=0).fit_transform(TfidfTransformer(sublinear_tf=True).fit_transform(X))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    lab = MiniBatchKMeans(K, random_state=0, n_init=5, batch_size=4096).fit_predict(Z)
    lens = np.array([e - s for s, e in docs]); ctoks = np.bincount(lab, weights=lens, minlength=K)
    meta[dom] = {"n_docs": len(docs), "cluster_tokens": ctoks.astype(int).tolist()}
    prev = []
    for d in [0, 1]:
        rng = np.random.default_rng(100 + d); order = [c for c in rng.permutation(K) if c not in prev]; chosen = list(order[:NCL])
        while ctoks[chosen].sum() < UNIQ: chosen.append(order[len(chosen)])
        for kind, idx in [("low", rng.permutation(np.where(np.isin(lab, chosen))[0])), ("high", rng.permutation(len(docs)))]:
            out = []; n = 0
            for i in idx:
                s, e = docs[i]; out.append(arr[s:e]); n += e - s
                if n >= UNIQ: break
            a = np.concatenate(out)[:UNIQ]; a.tofile(sub_dir / f"{kind}{d}_{dom}.bin")
            meta[dom][f"{kind}{d}"] = {"clusters": [int(c) for c in chosen] if kind == "low" else "all", "tokens": int(len(a))}
        prev = list(chosen)
        print(dom, d, meta[dom], flush=True)
def windows(ubin, pbin, p, seed):
    U = np.fromfile(ubin, dtype=np.uint16); M = np.fromfile(pbin, dtype=np.uint16); rng = np.random.default_rng(seed); texts = []
    for _ in range(NWIN):
        a = M if rng.random() < p else U; i = rng.integers(0, len(a) - CTX); texts.append(tok.decode(a[i:i + CTX].tolist()))
    return texts
arms = {f"{k}{d}": (sub_dir / f"{k}{d}_uspto.bin", sub_dir / f"{k}{d}_pubmed.bin", 0.5) for k in ["low", "high"] for d in [0, 1]}
for p in [0.0, 0.25, 0.5, 0.75, 1.0]: arms[f"sweep_p{int(p*100):03d}"] = (D / "uspto_train.bin", D / "pubmed_train.bin", p)
for name, (u, m, p) in arms.items():
    json.dump({"corpus": name, "num_batches": 20, "batch_size": 512, "seed": 7, "meta": {"source": f"512-token windows of arm {name}, p={p}"},
               "texts": windows(u, m, p, 7)}, open(D / "t2v_cache_A1" / f"{name}.json", "w"))
json.dump(meta, open(D / "subsets_meta.json", "w"), indent=1); print("SUBSETS_READY", flush=True)
