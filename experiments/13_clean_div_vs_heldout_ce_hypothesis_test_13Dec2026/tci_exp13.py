"""Exp 13 robustness addendum (requested by mega-QA): t_{G-1} 95% CIs for the A2 paired contrasts.
Not part of the pre-registered rule; reported alongside it."""
import csv, json, math, statistics as st, sys
from collections import defaultdict
T = {6: 2.4469, 7: 2.3646, 14: 2.1448}
rows = list(csv.DictReader(open(sys.argv[1])))
cfg = defaultdict(dict); fam = {}
for r in rows:
    cfg[r["config"]][r["dataset"]] = r; fam[r["config"]] = "gpt2_8" if not r["family"].startswith("LLaMA") else "llama_7"
out = {}
for subset in ["gpt2_8", "llama_7", "all15"]:
    cs = [c for c in cfg if subset == "all15" or fam[c] == subset]
    for ev in ["c4_ce", "owt2_ce"]:
        get = lambda c, d: float(cfg[c][d][ev])
        con = {"Mix-USPTO": [get(c, "Mix") - get(c, "USPTO") for c in cs],
               "Mix-PubMed": [get(c, "Mix") - get(c, "PubMed") for c in cs],
               "Mix-bestsingle": [get(c, "Mix") - min(get(c, "USPTO"), get(c, "PubMed")) for c in cs],
               "PubMed-USPTO": [get(c, "PubMed") - get(c, "USPTO") for c in cs]}
        for k, v in con.items():
            n = len(v); m = st.mean(v); se = st.stdev(v) / math.sqrt(n); t = T[n - 1]
            out[f"{subset}|{ev}|{k}"] = {"n": n, "mean": round(m, 4), "t_ci": [round(m - t * se, 4), round(m + t * se, 4)], "excludes0": (m + t * se < 0) or (m - t * se > 0)}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, v in out.items(): print(k, v)
