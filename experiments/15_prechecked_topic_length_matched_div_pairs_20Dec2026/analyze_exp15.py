"""Exp 15 analysis: implements exactly the decision rule in PROTOCOL.md. Usage: analyze_exp15.py <gate.json> <train_out_dir> <out.json>"""
import json, sys
import numpy as np
from scipy import stats
G = json.load(open(sys.argv[1])); O = sys.argv[2]
res = {"gate": {"passed_pairs": G["passed_pairs"], "n_passed": G["n_passed"], "train": G["train"]}, "pairs": {}}
if not G["train"]:
    res["decision"] = "AMBIGUOUS (manipulation gate failed: %d of 6 pairs passed, need >= 4)" % G["n_passed"]
else:
    for j in G["passed_pairs"]:
        lo = json.load(open(f"{O}/low{j}_s{j}.json")); hi = json.load(open(f"{O}/high{j}_s{j}.json"))
        res["pairs"][j] = {ev: {"low": lo["eval"][ev]["ce"], "high": hi["eval"][ev]["ce"], "delta": lo["eval"][ev]["ce"] - hi["eval"][ev]["ce"]}
                           for ev in ["c4_val", "wikitext103_val", "uspto_val", "pubmed_val"]}
        res["pairs"][j]["confirm_div"] = {"low": G["pairs"][str(j)]["confirm"]["div_low"], "high": G["pairs"][str(j)]["confirm"]["div_high"]}
    n = len(G["passed_pairs"])
    def summ(ev):
        d = np.array([res["pairs"][j][ev]["delta"] for j in G["passed_pairs"]]); m = d.mean(); sd = d.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n); k = int((d > 0).sum())
        sign_p = float(sum(stats.binom.pmf(i, n, 0.5) for i in range(k, n + 1)))
        return {"deltas": d.tolist(), "mean": float(m), "sd": float(sd), "ci95": [float(m - h), float(m + h)], "n_pos": k, "n": n, "sign_p_one_sided": sign_p}
    res["c4"] = summ("c4_val"); res["wikitext"] = summ("wikitext103_val")
    res["descr_uspto"] = summ("uspto_val"); res["descr_pubmed"] = summ("pubmed_val")
    lo_, hi_ = res["c4"]["ci95"]
    if lo_ > 0 and res["wikitext"]["mean"] > 0:
        res["decision"] = "SUPPORTED" + (" but below the smallest effect of interest" if hi_ < 0.02 else "")
    elif lo_ <= 0 and hi_ < 0.02:
        res["decision"] = "NOT SUPPORTED"
    else:
        res["decision"] = "AMBIGUOUS"
json.dump(res, open(sys.argv[3], "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "gate"}, indent=1))
