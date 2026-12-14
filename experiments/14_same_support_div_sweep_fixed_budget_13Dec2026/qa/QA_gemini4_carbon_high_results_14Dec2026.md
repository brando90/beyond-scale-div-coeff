1. **`AMBIGUOUS` (manipulation check failed) is strictly required** under Amendment A1 (`a2e9682`, [~/beyond-scale-div-coeff/experiments/14_same_support_div_sweep_fixed_budget_13Dec2026/PROTOCOL.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/14_same_support_div_sweep_fixed_budget_13Dec2026/PROTOCOL.md#L67-L100)) for *Beyond Scale: The Diversity Coefficient as a Data Quality Metric for Variability in Natural Language Data* (Transactions on Machine Learning Research, TMLR #10746).
`SUPPORTED` and `NOT SUPPORTED` require Task2Vec diversity (`div`) gaps `>=0.012` per draw; both missed (`d=0:−0.0193`, reversed; `d=1:+0.0096`).
Without that gate, Colossal Clean Crawled Corpus (`C4`) cross-entropy (`CE`) difference `Δ=−0.0698` (`t_3` 95% confidence interval (`CI`) `[−0.507,+0.367]`, `2/4>0`) still misses `NOT SUPPORTED` (`+0.367>=0.02`, spans `0`) and `SUPPORTED`.
Post-hoc flipping `d=0` by `div` (`+0.2351`, `t_3 [0.091,0.379]`) breaks pre-registration and vanishes across `n=2` draws (`t_1 [−0.652,+1.122]`).

2. **Pseudo-replication, rounding errors, and `128`-token truncation:** `t_3` pseudo-replicates `2` seeds inside `2` draws; draw-level (`n=2`) `t_1 CI` widens ~7× to `[−3.057,+2.918]` (United States Patent and Trademark Office (`USPTO`) `[0.139,0.262]` becomes `[−0.153,+0.554]`).
In `results.md`, PubMed `Δ` is `+0.405 [0.348,0.462]` (not `+0.406 [0.348,0.463]`), `USPTO` `+0.200` (not `+0.201`), `"All runs"` mislabels `8` sweep runs, and realized PubMed fraction (`p`) hits `0.502` (`0.505` at `p050_s1`, gap `0.066>0.053`).
[~/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/11_tmlr_10746_revision_controls_and_audit_start_28Nov2026/run_exp_a2_baselines_modern.py#L248) truncates `"512-token windows"` to `128` tokens; `analyze_A1.py` leaves `res["pairs"]=[]`, redundant `P["mean"]<0 and hi<0`, a `dict` `t2v()` bug, and no `P1/P2`.

3. **Disclaimed, but `1/24≈0.042` overstates:** `1/24` is **one-sided**; two-sided `p-val` for Spearman `|ρ|=1` (Kendall `τ=−1.0`) at `n=4` is `2/24≈0.083`.
`HIGH0` (`0.1724`) and `HIGH1` (`0.1734`) are duplicate uniform draws (`z=1.00`, `p-val=0.32`), leaving `3` regimes (`1/3` two-sided); WikiText-103 Pearson `r=−0.939` (`p-val=0.061`) and `sweep_p050` (`div=0.1729`, `C4 CE=6.566`, `ρ=−0.70`) are omitted.
Crucially, `LOW0` (`6.460`, `15M` unique) beats `sweep_p050` (`6.566`, `120M` unique) on `C4` with `+0.41/+0.23` worse in-domain `CE`, proving **cluster-to-C4 proximity**.

4. **Honest claim:** At matched scale, `50/50 USPTO+PubMed` beats either single domain on `C4` (`15/15` configs in [~/beyond-scale-div-coeff/experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/results.md](file:///Users/brandomiranda/beyond-scale-div-coeff/experiments/13_clean_div_vs_heldout_ce_hypothesis_test_13Dec2026/results.md), `−0.129`; `−0.105` at `45M/50M`, `−0.157` at `p=0.75`) with higher `div`, **but** `div` stays correlational and coverage/proximity-confounded (drop `"nats/div"` slopes).
**Overnight 2-A4000 graphics processing unit (`GPU`) test (~5.5h, `HF_HOME` on `/dfs`):** Split `60M`-token `USPTO`/`PubMed` `.bin` pools into **`N=12` disjoint `p=0.5` arms** (`5M` unique/domain, `50M` train, `1` seed/arm; seed standard deviation `<=0.05` vs draw `~0.27`) across `{1,2,4,12}` clusters, testing `β_div<0` (`9` degrees of freedom) in `CE_C4=α+β_div·div+γ·CE_3gram(C4|arm)+ε`.

OVERALL: AGREE with AMBIGUOUS

**Top 3 fixes to `results.md`:**
1. Add draw-level `t_1 C4 CI [−3.057,+2.918]` and disclose `128`-token Task2Vec truncation.
2. Give two-sided `2/24≈0.083` (`1/3` collapsing `HIGH0/HIGH1`), `τ=−1.0`, WikiText `r=−0.939`, and `LOW0<sweep_p050` (`6.460<6.566`) proximity confounding.
3. Fix `PubMed Δ` (`+0.405 [0.348,0.462]`), `USPTO Δ` (`+0.200`), realized `p` (`0.501–0.502` primary; `0.500–0.505` all `p=0.5`), and primary `<=0.052` seed-diff scope.

**Next steps:**
- `[p 8/10]` Patch `results.md` and `analyze_A1.py`.
- `[p 7/10]` Run `N=12` disjoint-arm test on `2 A4000`s.
- `[p 5/10]` Revise TMLR #10746 for Brando Miranda without causal slopes.

**TLDR-end:** [bsdc: Exp 14 A1 mega-QA] `AMBIGUOUS` holds; fix rounding, `128`-token truncation, `t_3` pseudo-replication, and `LOW0<sweep_p050` proximity confounding.
