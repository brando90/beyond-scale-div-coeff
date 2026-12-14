"""Exp 14 amendment A1 analysis: implements exactly the A1 decision rule in PROTOCOL.md (committed a2e9682 before any run).
Primary: Delta_ds = CE_C4(LOW_d, s) - CE_C4(HIGH_d, s), d in {0,1}, s in {0,1}; mean, t_3 95% CI.
Manipulation check: div(HIGH_d) - div(LOW_d) >= 0.012 for both d (token-window Task2Vec, Exp 11 A2 pipeline).
Secondary (descriptive): WikiText-103 Delta; sweep P3 (mix50 - best single) and per-arm CE/div."""
import json, glob, sys
from pathlib import Path
import numpy as np
from scipy import stats

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs_A1")
def load(n): return json.load(open(OUT / f"{n}.json"))
def ce(r, ev): return r["eval"][ev]["ce"]
def t2v(n):
    f = OUT / "t2v" / f"{n}_seed42.json"
    if not f.exists(): return None
    d = json.load(open(f)); return d["task2vec"]["mean"] if "task2vec" in d else d
res = {"design": "A1", "pairs": [], "div": {}}
for k in ["high0", "low0", "high1", "low1"]: res["div"][k] = t2v(k)
gaps = {d: (res["div"][f"high{d}"] - res["div"][f"low{d}"]) if None not in (res["div"][f"high{d}"], res["div"][f"low{d}"]) else None for d in (0, 1)}
res["div_gap_high_minus_low"] = gaps
manip = all(g is not None and g >= 0.012 for g in gaps.values())
res["manipulation_passes"] = manip
def deltas(ev):
    out = []
    for d in (0, 1):
        for s in (0, 1):
            lo, hi = load(f"low{d}_s{s}"), load(f"high{d}_s{s}")
            out.append({"d": d, "s": s, "ce_low": ce(lo, ev), "ce_high": ce(hi, ev), "delta": ce(lo, ev) - ce(hi, ev)})
    x = np.array([o["delta"] for o in out]); m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x)); t = stats.t.ppf(0.975, len(x) - 1)
    return {"pairs": out, "mean": m, "sd": x.std(ddof=1), "t3_ci": [m - t * se, m + t * se], "n_pos": int((x > 0).sum()), "n": len(x)}
P = deltas("c4_val"); W = deltas("wikitext103_val")
res["primary_c4"] = P; res["secondary_wikitext"] = W
for ev in ["pubmed_val", "uspto_val"]:
    try: res[f"descr_{ev}"] = deltas(ev)
    except KeyError: pass
lo, hi = P["t3_ci"]
if manip and P["mean"] > 0 and P["n_pos"] == 4 and lo > 0 and W["mean"] > 0: dec = "SUPPORTED"
elif manip and (hi < 0.02 or (P["mean"] < 0 and hi < 0)): dec = "NOT SUPPORTED"
else: dec = "AMBIGUOUS" + ("" if manip else " (manipulation check failed)")
res["decision"] = dec
# secondary sweep (descriptive)
sw = {}
for f in sorted(glob.glob(str(OUT / "p[0-9][0-9][0-9]_s*.json"))):
    r = json.load(open(f)); sw.setdefault(r["p_pubmed"], {})[r["seed"]] = {k: v["ce"] for k, v in r["eval"].items()}
res["sweep"] = {str(p): v for p, v in sorted(sw.items())}
res["sweep_div"] = {p: t2v(f"sweep_p{p}") for p in ["000", "025", "050", "075", "100"]}
if all(p in sw for p in (0.0, 0.5, 1.0)):
    m = {p: np.mean([sw[p][s]["c4_val"] for s in sw[p]]) for p in (0.0, 0.5, 1.0)}
    best = 0.0 if m[0.0] < m[1.0] else 1.0
    res["P3_c4_mix50_minus_best_single"] = {"mean": m[0.5] - m[best], "best_single_p": best,
        "seed_paired": [sw[0.5][s]["c4_val"] - sw[best][s]["c4_val"] for s in sw[0.5] if s in sw[best]]}
json.dump(res, open(OUT / "exp14_A1_results.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float))
