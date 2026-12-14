"""Exp 14 analysis: implements exactly the pre-registered rule in PROTOCOL.md (P1-P4 + decision)."""
import json, glob, sys
from pathlib import Path
import numpy as np
from scipy import stats

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
runs = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / "p*_s*.json")))]
div = {}
for f in glob.glob(str(OUT / "t2v" / "mix_p*_seed42.json")):
    d = json.load(open(f)); div[int(Path(f).name[5:8]) / 100] = d["task2vec"]["mean"]
res = {"n_runs": len(runs), "div": div, "runs": [{"p": r["p_pubmed"], "seed": r["seed"], **{k: v["ce"] for k, v in r["eval"].items()}} for r in runs]}
INTERIOR = [0.1, 0.25, 0.5, 0.75, 0.9]

def ols_hc3(y, X):
    XtX_inv = np.linalg.inv(X.T @ X); b = XtX_inv @ X.T @ y; e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    meat = X.T @ (X * (e / (1 - h))[:, None] ** 2); V = XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.diag(V))

def p1(evalname):
    rows = [(r["p_pubmed"], r["eval"][evalname]["ce"]) for r in runs if round(r["p_pubmed"], 2) in INTERIOR and round(r["p_pubmed"], 2) in div]
    if len(rows) < 4: return {"error": f"only {len(rows)} interior runs with div"}
    p = np.array([x[0] for x in rows]); y = np.array([x[1] for x in rows]); d = np.array([div[round(x, 2)] for x in p])
    X = np.column_stack([np.ones_like(p), d, p]); b, se = ols_hc3(y, X)
    dof = len(y) - 3; t = stats.t.ppf(0.975, dof) if dof > 0 else np.nan
    r2 = np.corrcoef(d, p)[0, 1] ** 2; vif = 1 / (1 - r2) if r2 < 1 else np.inf
    rng = np.random.default_rng(0); arms = sorted(set(np.round(p, 2))); boots = []
    for _ in range(10000):
        pick = rng.choice(arms, len(arms), replace=True); idx = np.concatenate([np.where(np.round(p, 2) == a)[0] for a in pick])
        Xb = X[idx]
        if np.linalg.matrix_rank(Xb) < 3: continue
        boots.append(np.linalg.lstsq(Xb, y[idx], rcond=None)[0][1])
    boots = np.array(boots)
    return {"n": len(y), "beta_div": b[1], "hc3_ci": [b[1] - t * se[1], b[1] + t * se[1]], "gamma_p": b[2],
            "boot_ci": list(np.percentile(boots, [2.5, 97.5])) if len(boots) else None, "n_boot_valid": int(len(boots)), "vif_div": vif}

res["P1_c4"] = p1("c4_val"); res["P2_wikitext"] = p1("wikitext103_val")
def mean_ce(pv, ev): v = [r["eval"][ev]["ce"] for r in runs if abs(r["p_pubmed"] - pv) < 1e-9]; return (np.mean(v), v) if v else (None, v)
m5, v5 = mean_ce(0.5, "c4_val"); m0, _ = mean_ce(0.0, "c4_val"); m1, _ = mean_ce(1.0, "c4_val")
if None not in (m5, m0, m1):
    best = 0.0 if m0 < m1 else 1.0
    pairs = [(r5["eval"]["c4_val"]["ce"] - rb["eval"]["c4_val"]["ce"]) for r5 in runs if r5["p_pubmed"] == 0.5 for rb in runs if rb["p_pubmed"] == best and rb["seed"] == r5["seed"]]
    res["P3_c4_mix50_minus_best_single"] = {"mean": m5 - min(m0, m1), "best_single_p": best, "seed_paired": pairs}
for ev in ["c4_val", "wikitext103_val"]:
    ps = sorted(k for k in div if mean_ce(k, ev)[0] is not None)
    if len(ps) >= 3:
        rho, pv = stats.spearmanr([div[k] for k in ps], [mean_ce(k, ev)[0] for k in ps]); res[f"P4_spearman_{ev}"] = {"rho": rho, "p": pv, "arms": ps}
P1, P2 = res["P1_c4"], res["P2_wikitext"]
if "error" in P1: dec = "PENDING (" + P1["error"] + ")"
elif P1["vif_div"] > 10: dec = "AMBIGUOUS (VIF>10: beta_div unidentifiable)"
elif P1["beta_div"] < 0 and P1["hc3_ci"][1] < 0 and P1["boot_ci"] and P1["boot_ci"][1] < 0 and P2.get("beta_div", 1) < 0: dec = "SUPPORTED"
elif P1["hc3_ci"][0] <= 0 <= P1["hc3_ci"][1] or P1["beta_div"] > 0: dec = "NOT SUPPORTED"
else: dec = "AMBIGUOUS"
res["decision"] = dec
json.dump(res, open(OUT / "exp14_results.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1, default=float))
