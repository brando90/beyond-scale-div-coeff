"""Exp 15 candidate construction: topic- and length-matched, disjoint LOW (near-centroid) vs HIGH (peripheral) arms.
Per domain: refit the Exp 14 clustering (k=16, same code/seed), split docs into 6 disjoint folds stratified by
cluster x length bin (20 equal-frequency bins over the domain pool), and within each fold x stratum split docs into a nearer half and a farther half by
cosine distance to the cluster centroid, balancing tokens. LOW_j = nearer halves of fold j; HIGH_j = farther halves.
Each half is truncated to UNIQ tokens per domain (doc order shuffled with a fixed seed)."""
import numpy as np, scipy.sparse as sp, json, sys, hashlib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoTokenizer
D = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
K, NF, CTX, EOT = 16, 6, 512, 50256
UNIQ = int(sys.argv[3]) if len(sys.argv) > 3 else 4_800_000
NWIN = 10240
tok = AutoTokenizer.from_pretrained("gpt2")
def docs_of(arr):
    cut = np.where(arr == EOT)[0] + 1; s = np.concatenate([[0], cut[:-1]]); return list(zip(s.tolist(), cut.tolist()))
meta = {"uniq_per_domain": UNIQ, "k": K, "folds": NF}; arms = {}
for dom in ["uspto", "pubmed"]:
    arr = np.fromfile(D / f"{dom}_train.bin", dtype=np.uint16); docs = docs_of(arr)
    rows = np.concatenate([np.full(e - s, i) for i, (s, e) in enumerate(docs)]); cols = arr[: docs[-1][1]].astype(np.int64)
    X = sp.csr_matrix((np.ones_like(rows, dtype=np.float32), (rows, cols)), shape=(len(docs), 50257)); X.sum_duplicates()
    Z = TruncatedSVD(100, random_state=0).fit_transform(TfidfTransformer(sublinear_tf=True).fit_transform(X))
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    lab = MiniBatchKMeans(K, random_state=0, n_init=5, batch_size=4096).fit(Z)
    C = lab.cluster_centers_; C /= np.linalg.norm(C, axis=1, keepdims=True); lab = lab.labels_
    np.save(OUT / f"labels_{dom}.npy", lab)
    lens = np.array([e - s for s, e in docs]); disp = 1 - (Z * C[lab]).sum(1)
    NLB = 20; qs = np.quantile(lens, np.arange(1, NLB) / NLB); lq = np.searchsorted(qs, lens, side="right")
    strat = lab * NLB + lq
    rng = np.random.default_rng(1500); fold = np.full(len(docs), -1)
    for s_ in np.unique(strat):
        idx = np.where(strat == s_)[0]; idx = rng.permutation(idx)
        fold[idx] = np.arange(len(idx)) % NF
    dm = {"n_docs": len(docs), "labels_sha256": hashlib.sha256(lab.astype(np.int16).tobytes()).hexdigest(),
          "cluster_tokens": np.bincount(lab, weights=lens, minlength=K).astype(int).tolist(), "pairs": {}}
    for j in range(NF):
        near, far = [], []
        for s_ in np.unique(strat):
            idx = np.where((strat == s_) & (fold == j))[0]
            if len(idx) == 0: continue
            o = idx[np.lexsort((idx, disp[idx]))]  # nearest first
            cum = np.cumsum(lens[o]); half = cum[-1] / 2
            cut = int(np.searchsorted(cum, half)) + 1  # nearer half includes the doc that crosses the midpoint
            near += o[:cut].tolist(); far += o[cut:].tolist()
        pj = {}
        for kind, ids in [("low", near), ("high", far)]:
            r2 = np.random.default_rng(2000 + j); ids = list(r2.permutation(ids))
            out = []; n = 0
            for i in ids:
                s, e = docs[i]; out.append(arr[s:e]); n += e - s
                if n >= UNIQ: break
            a = np.concatenate(out)[:UNIQ]; a.tofile(OUT / f"{kind}{j}_{dom}.bin")
            used = ids[:len(out)]
            cl = np.bincount(lab[used], weights=lens[used], minlength=K); 
            pj[kind] = {"tokens": int(len(a)), "n_docs": len(used), "pool_tokens": int(lens[ids].sum()),
                        "median_len": float(np.median(lens[used])), "mean_log_len": float(np.mean(np.log(lens[used]))),
                        "sd_log_len": float(np.std(np.log(lens[used]), ddof=1)),
                        "cluster_share": (cl / cl.sum()).round(5).tolist(), "mean_disp": float(np.mean(disp[used]))}
        # balance diagnostics
        for kind in ["low", "high"]: pass
        L, Hh = pj["low"], pj["high"]
        sp_ = np.sqrt((L["sd_log_len"]**2 + Hh["sd_log_len"]**2) / 2)
        p = np.array(L["cluster_share"]); q = np.array(Hh["cluster_share"]); m = (p + q) / 2
        def kl(a, b):
            msk = a > 0; return float(np.sum(a[msk] * np.log2(a[msk] / b[msk])))
        pj["smd_log_len"] = float((L["mean_log_len"] - Hh["mean_log_len"]) / sp_) if sp_ > 0 else 0.0
        pj["js_cluster_bits"] = 0.5 * kl(p, m) + 0.5 * kl(q, m)
        dm["pairs"][j] = pj
        print(dom, j, "low pool", L["pool_tokens"], "high pool", Hh["pool_tokens"], "smd", round(pj["smd_log_len"], 3),
              "js", round(pj["js_cluster_bits"], 4), "medlen", L["median_len"], Hh["median_len"], "disp", round(L["mean_disp"], 3), round(Hh["mean_disp"], 3), flush=True)
    meta[dom] = dm
def windows(ubin, pbin, p, seed):
    U = np.fromfile(ubin, dtype=np.uint16); M = np.fromfile(pbin, dtype=np.uint16); rng = np.random.default_rng(seed); texts = []
    for _ in range(NWIN):
        a = M if rng.random() < p else U; i = rng.integers(0, len(a) - CTX); texts.append(tok.decode(a[i:i + CTX].tolist()))
    return texts
for sub, seed in [("t2v_screen", 7), ("t2v_confirm", 1007)]:
    (OUT / sub).mkdir(exist_ok=True)
    for j in range(NF):
        for kind in ["low", "high"]:
            name = f"{kind}{j}"
            json.dump({"corpus": name, "num_batches": 20, "batch_size": 512, "seed": seed,
                       "meta": {"source": f"512-token windows of arm {name}, p=0.5, window seed {seed}"},
                       "texts": windows(OUT / f"{kind}{j}_uspto.bin", OUT / f"{kind}{j}_pubmed.bin", 0.5, seed)},
                      open(OUT / sub / f"{name}.json", "w"))
    print("CACHES", sub, flush=True)
json.dump(meta, open(OUT / "pairs_meta.json", "w"), indent=1); print("PAIRS_READY", flush=True)
