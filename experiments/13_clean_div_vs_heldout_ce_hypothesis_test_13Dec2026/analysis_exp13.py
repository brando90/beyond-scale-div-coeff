"""Exp 13: clean-coefficient re-test of H1 (diversity beyond scale). Implements PROTOCOL.md (d005d97) A1-A5 exactly.
Inputs: paper Tables 8-9 parsed from paper_latex/TMLR_2026_BeyondScale/99_appendix.tex (CE = ln(perplexity), which the
caption says carries the higher-precision CE), clean Exp 11 A2 coefficients, Exp 08 per-doc C4 NLLs (optional)."""
import json, math, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEX = REPO / "paper_latex/TMLR_2026_BeyondScale/99_appendix.tex"
EXP08 = Path(os.environ.get("EXP08_DIR", "/dfs/scratch0/brando9/beyond_scale_exp08_out"))
OUT = HERE / "outputs"; (HERE / "data").mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
B = 10_000; RNG = np.random.default_rng(0)
DIV = {"clean": {"USPTO": 0.1609, "PubMed": 0.1729, "Mix": 0.1799},
       "legacy": {"USPTO": 0.158, "PubMed": 0.168, "Mix": 0.195}}

# ---------- parse Tables 8-9 ----------
tex = TEX.read_text()
def block(label):
    end = tex.index(r"\label{%s}" % label); start = tex.rindex(r"\begin{tabularx}", 0, end)
    return tex[start:end]
num = r"([0-9.]+) \(([0-9.]+)\)"
rows = []; cur = None
for lab in ["tab:div_vs_ce_val", "tab:div_vs_ce_val_cont"]:
    for line in block(lab).splitlines():
        line = line.strip()
        if "&" not in line or line.startswith("Architecture"): continue
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        if len(cells) < 5: continue
        arch, toks, ds, owt, c4 = cells[:5]
        if arch != "-": cur = (arch, toks)
        m1, m2 = re.match(num, owt), re.match(num, c4)
        if not (m1 and m2): continue
        dsn = {"USPTO": "USPTO", "PubMed": "PubMed", "USPTO + PubMed": "Mix"}[ds]
        rows.append(dict(arch=cur[0], tokens_str=cur[1], dataset=dsn,
                         owt2_ce_printed=float(m1.group(1)), owt2_ppl=float(m1.group(2)),
                         c4_ce_printed=float(m2.group(1)), c4_ppl=float(m2.group(2))))
df = pd.DataFrame(rows)
def tok(s):
    v, u = re.match(r"([0-9.]+)([MB])", s).groups(); return float(v) * (1e6 if u == "M" else 1e9)
def par(a):
    if a.startswith("LLaMA"): return 7e9
    v, u = re.search(r"-([0-9.]+)([MB])", a).groups(); return float(v) * (1e6 if u == "M" else 1e9)
df["family"] = np.where(df.arch.str.startswith("LLaMA"), "LLaMA2", "GPT2")
df["params"] = df.arch.map(par); df["tokens"] = df.tokens_str.map(tok)
df["config"] = df.arch + " | " + df.tokens_str
for ev in ["owt2", "c4"]:
    df[f"{ev}_ce"] = np.log(df[f"{ev}_ppl"])
    df[f"{ev}_ce_gap_vs_printed"] = (df[f"{ev}_ce"] - df[f"{ev}_ce_printed"]).abs()
for k, d in DIV.items(): df[f"div_{k}"] = df.dataset.map(d)
assert len(df) == 45 and df.config.nunique() == 15 and (df.groupby("config").size() == 3).all(), df.groupby("config").size()
df.to_csv(HERE / "data/ce_tables_8_9.csv", index=False)

# ---------- helpers ----------
EVALS = ["c4", "owt2"]
SUBSETS = {"all15": lambda d: d, "gpt2_8": lambda d: d[d.family == "GPT2"], "llama_7": lambda d: d[d.family == "LLaMA2"]}
def wide(d, ev): return d.pivot(index="config", columns="dataset", values=f"{ev}_ce")
def fe_slope(d, ev, divk):
    x = d[f"div_{divk}"] - d.groupby("config")[f"div_{divk}"].transform("mean")
    y = d[f"{ev}_ce"] - d.groupby("config")[f"{ev}_ce"].transform("mean")
    return float((x * y).sum() / (x * x).sum())
def fe_slope_ci(d, ev, divk):
    # FE (within-config) OLS slope = sum_c Sxy_c / sum_c Sxx_c, so a cluster bootstrap over configs resamples (Sxy_c, Sxx_c).
    sxy, sxx = [], []
    for _, g in d.groupby("config"):
        x = g[f"div_{divk}"] - g[f"div_{divk}"].mean(); y = g[f"{ev}_ce"] - g[f"{ev}_ce"].mean()
        sxy.append(float((x * y).sum())); sxx.append(float((x * x).sum()))
    sxy, sxx = np.array(sxy), np.array(sxx); idx = RNG.integers(0, len(sxy), size=(B, len(sxy)))
    vals = sxy[idx].sum(1) / sxx[idx].sum(1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
def mean_ci(v):
    v = np.asarray(v, float); idx = RNG.integers(0, len(v), size=(B, len(v))); m = v[idx].mean(1)
    return float(v.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
def sign_test(v):
    v = np.asarray(v); neg, pos = int((v < 0).sum()), int((v > 0).sum())
    p = stats.binomtest(neg, neg + pos, 0.5).pvalue if neg + pos else float("nan")
    return dict(n_neg=neg, n_pos=pos, n_tie=int((v == 0).sum()), p_two_sided=float(p))
def excl0(ci, direction="neg"):
    return (ci[1] < 0) if direction == "neg" else (ci[0] > 0)

res = {"n_rows": 45, "max_abs_gap_lnppl_vs_printed_ce": float(df[["c4_ce_gap_vs_printed", "owt2_ce_gap_vs_printed"]].max().max())}
# ---------- A1 ----------
res["A1"] = {}
for divk in ["clean", "legacy"]:
    for sn, sf in SUBSETS.items():
        d = sf(df)
        for ev in EVALS:
            s = fe_slope(d, ev, divk); ci = fe_slope_ci(d, ev, divk)
            rng_ce = float(d[f"{ev}_ce"].max() - d[f"{ev}_ce"].min())
            res["A1"][f"{divk}|{sn}|{ev}"] = dict(slope_nats_per_unit_div=s, ci95=ci, ci_excludes0_neg=excl0(ci),
                                                   nats_per_0p01_div=s * 0.01, ce_range_across_rows=rng_ce)
# ---------- A2 ----------
res["A2"] = {}
for sn, sf in SUBSETS.items():
    d = sf(df)
    for ev in EVALS:
        w = wide(d, ev)
        contrasts = {"Mix-USPTO": w.Mix - w.USPTO, "Mix-PubMed": w.Mix - w.PubMed, "PubMed-USPTO": w.PubMed - w.USPTO,
                     "Mix-bestsingle": w.Mix - w[["USPTO", "PubMed"]].min(axis=1)}
        for cn, v in contrasts.items():
            m, ci = mean_ci(v.values)
            res["A2"][f"{sn}|{ev}|{cn}"] = dict(mean=m, ci95=ci, ci_excludes0_neg=excl0(ci), ci_entirely_ge0=ci[0] >= 0,
                                                 **sign_test(v.values), per_config={k: float(x) for k, x in v.items()})
# ---------- A3 / A4 ----------
res["A3"], res["A4"] = {}, {}
for ev in EVALS:
    per = []
    for c, g in df.groupby("config"):
        x, y = g.div_clean.values, g[f"{ev}_ce"].values
        sl = float(np.polyfit(x, y, 1)[0]); rho = float(stats.spearmanr(x, y).statistic)
        per.append(dict(config=c, family=g.family.iloc[0], lp=math.log10(g.params.iloc[0]), lt=math.log10(g.tokens.iloc[0]), slope=sl, rho=rho))
    p = pd.DataFrame(per); p.to_csv(OUT / f"A3_per_config_slopes_{ev}.csv", index=False)
    for sn, pp in {"all15": p, "gpt2_8": p[p.family == "GPT2"]}.items():
        out = {}
        for cov in ["lp", "lt"]:
            if pp[cov].nunique() < 3: continue
            rs = float(stats.spearmanr(pp[cov], pp.slope).statistic)
            bs = []
            for _ in range(B):
                q = pp.sample(len(pp), replace=True, random_state=int(RNG.integers(1 << 31)))
                if q[cov].nunique() > 1 and q.slope.nunique() > 1: bs.append(stats.spearmanr(q[cov], q.slope).statistic)
            out[f"spearman_slope_vs_log10_{'params' if cov=='lp' else 'tokens'}"] = dict(rho=rs, ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
        res["A3"][f"{sn}|{ev}"] = out
        res["A4"][f"{sn}|{ev}"] = dict(n_configs=len(pp), n_negative_slope=int((pp.slope < 0).sum()),
                                       n_rho_eq_minus1=int((pp.rho <= -0.999).sum()), mean_rho=float(pp.rho.mean()))
# ---------- A5: Exp 08 per-doc C4 NLL, paired doc bootstrap ----------
CORRUPT = {"nll_gpt2-204M-USPTOandPubMedAbs.npz", "nll_gpt2-810M-2.2B-USPTOAndPubMedAbs.npz"}  # wte byte-identical to USPTO ckpts (Exp 11 A6)
res["A5"] = {"source": str(EXP08), "excluded_corrupt_mix_artifacts": sorted(CORRUPT)}
if EXP08.exists():
    files = {f.name: f for f in EXP08.glob("nll_gpt2-*.npz")}
    fam = {}
    for n in files:
        m = re.match(r"nll_gpt2-(.+?)-(USPTOAndPubMedAbs|USPTOandPubMedAbs|PubMedAbs|USPTO)\.npz", n)
        if m: fam.setdefault(m.group(1), {})[{"PubMedAbs": "PubMed", "USPTO": "USPTO"}.get(m.group(2), "Mix")] = n
    B5 = 2000
    for f, dd in sorted(fam.items()):
        dd = {k: v for k, v in dd.items() if v not in CORRUPT}
        if len(dd) < 2:
            res["A5"][f] = {"skipped": "fewer than 2 valid conditions", "available": sorted(dd)}; continue
        L = {k: np.load(files[v]) for k, v in dd.items()}
        ntok = next(iter(L.values()))["ntok"]
        assert all(np.array_equal(z["ntok"], ntok) for z in L.values())
        tot = {k: z["nll"] * z["ntok"] for k, z in L.items()}
        ce = {k: float(t.sum() / ntok.sum()) for k, t in tot.items()}
        r = {"token_weighted_c4_ce": ce, "n_docs": int(len(ntok))}
        idx = np.random.default_rng(1).integers(0, len(ntok), size=(B5, len(ntok)))
        for a, b in [("Mix", "USPTO"), ("Mix", "PubMed"), ("PubMed", "USPTO")]:
            if a in tot and b in tot:
                diff = (tot[a][idx].sum(1) - tot[b][idx].sum(1)) / ntok[idx].sum(1)
                r[f"{a}-{b}"] = dict(diff=ce[a] - ce[b], ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))])
        res["A5"][f] = r

# ---------- pre-registered decision rule (PROTOCOL section 4) ----------
A1, A2 = res["A1"], res["A2"]
conf = all(A1[f"clean|{s}|{e}"]["ci_excludes0_neg"] for s in ["gpt2_8", "all15"] for e in EVALS) \
    and all(A2[f"gpt2_8|{e}|Mix-bestsingle"]["ci_excludes0_neg"] for e in EVALS) \
    and all(A2[f"gpt2_8|{e}|PubMed-USPTO"]["ci_excludes0_neg"] for e in EVALS)
refu = any(A1[f"clean|gpt2_8|{e}"]["ci95"][0] >= 0 for e in EVALS) \
    or all(A2[f"gpt2_8|{e}|Mix-bestsingle"]["ci_entirely_ge0"] for e in EVALS)
res["decision"] = dict(confirmed=bool(conf), refuted=bool(refu and not conf),
                       verdict="CONFIRMED" if conf else ("REFUTED" if refu else "INCONCLUSIVE"),
                       criteria={**{f"A1 clean {s} {e} CI<0": A1[f"clean|{s}|{e}"]["ci_excludes0_neg"] for s in ["gpt2_8", "all15"] for e in EVALS},
                                 **{f"A2 gpt2_8 {e} Mix-bestsingle CI<0": A2[f"gpt2_8|{e}|Mix-bestsingle"]["ci_excludes0_neg"] for e in EVALS},
                                 **{f"A2 gpt2_8 {e} PubMed-USPTO CI<0": A2[f"gpt2_8|{e}|PubMed-USPTO"]["ci_excludes0_neg"] for e in EVALS}})
json.dump(res, open(OUT / "exp13_results.json", "w"), indent=1)
print(json.dumps(res["decision"], indent=1))
