"""Exp 15 pre-training gate (PROTOCOL.md). Reads Task2Vec screening + confirmation outputs and pair metadata.
Pair j passes iff ALL of:
  (1) screening gap   div_s(HIGH_j) - div_s(LOW_j) >= 0.012   (window seed 7, probe seed 42)
  (2) confirmation gap div_c(HIGH_j) - div_c(LOW_j) >= 0.012  (window seed 1007, probe seed 1042)
  (3) confirmation two-sided 95% CI of the gap, gap +/- 1.96*sqrt(se_jack_H^2 + se_jack_L^2), has lower bound > 0
  (4) topic match: JS divergence (bits) of k=16 cluster-token shares <= 0.02 in each domain
  (5) length match: |SMD| of log document length <= 0.10 in each domain
  (6) both arms have exactly the registered unique-token count in each domain
Train the passing pairs iff at least 4 pass; otherwise do not train (AMBIGUOUS: manipulation gate failed)."""
import json, sys, math
from pathlib import Path
T = Path(sys.argv[1]); META = Path(sys.argv[2]); OUT = Path(sys.argv[3])
UNIQ = 4_800_000
def load(sub, arm):
    p = T / sub / f"{arm}_seed{42 if sub == 'screen' else 1042}.json"
    if not p.exists(): return None
    t = json.load(open(p))["task2vec"]; return {"div": t["mean"], "se_jack": t["se_jack"], "ci_boot": [t["ci_boot_low"], t["ci_boot_high"]]}
meta = json.load(open(META)); res = {"pairs": {}, "rule": __doc__}
for j in range(6):
    r = {}
    for phase in ["screen", "confirm"]:
        lo, hi = load(phase, f"low{j}"), load(phase, f"high{j}")
        if lo is None or hi is None: r[phase] = None; continue
        gap = hi["div"] - lo["div"]; se = math.sqrt(hi["se_jack"]**2 + lo["se_jack"]**2)
        r[phase] = {"div_low": lo["div"], "div_high": hi["div"], "gap": gap, "se_gap": se, "gap_ci95": [gap - 1.96*se, gap + 1.96*se]}
    bal = {d: {"js_cluster_bits": meta[d]["pairs"][str(j)]["js_cluster_bits"], "smd_log_len": meta[d]["pairs"][str(j)]["smd_log_len"],
               "tokens_low": meta[d]["pairs"][str(j)]["low"]["tokens"], "tokens_high": meta[d]["pairs"][str(j)]["high"]["tokens"]} for d in ["uspto", "pubmed"]}
    r["balance"] = bal
    if r["screen"] is None or r["confirm"] is None:
        r["passes"] = None; r["missing"] = True
    else:
        checks = {"screen_gap>=0.012": r["screen"]["gap"] >= 0.012,
                  "confirm_gap>=0.012": r["confirm"]["gap"] >= 0.012,
                  "confirm_gap_ci_low>0": r["confirm"]["gap_ci95"][0] > 0,
                  "js<=0.02": all(bal[d]["js_cluster_bits"] <= 0.02 for d in bal),
                  "|smd|<=0.10": all(abs(bal[d]["smd_log_len"]) <= 0.10 for d in bal),
                  "tokens_exact": all(bal[d]["tokens_low"] == UNIQ and bal[d]["tokens_high"] == UNIQ for d in bal)}
        r["checks"] = checks; r["passes"] = all(checks.values())
    res["pairs"][j] = r
passed = [j for j in range(6) if res["pairs"][j]["passes"]]
res["passed_pairs"] = passed; res["n_passed"] = len(passed)
res["train"] = len(passed) >= 4 and all(res["pairs"][j]["passes"] is not None for j in range(6))
res["gate_complete"] = all(res["pairs"][j]["passes"] is not None for j in range(6))
json.dump(res, open(OUT, "w"), indent=1)
for j in range(6):
    r = res["pairs"][j]
    s = r["screen"]; c = r["confirm"]
    print(f"pair {j}: screen " + (f"low {s['div_low']:.4f} high {s['div_high']:.4f} gap {s['gap']:+.4f}" if s else "missing") +
          " | confirm " + (f"low {c['div_low']:.4f} high {c['div_high']:.4f} gap {c['gap']:+.4f} CI [{c['gap_ci95'][0]:+.4f},{c['gap_ci95'][1]:+.4f}]" if c else "missing") +
          f" | passes {r['passes']}")
print("PASSED", passed, "TRAIN" if res["train"] else "NO_TRAIN", "complete" if res["gate_complete"] else "incomplete")
