**1. Verdict.** INCONCLUSIVE is the correct reading of your rule; don't upgrade it. I checked `analysis_exp13.py` (lines 156–162). CONFIRMED needs all 6 criteria, and gpt2_8 C4 PubMed−USPTO misses with an upper CI (confidence interval) bound of +0.0002. No REFUTED criterion fires. Two caveats: the bootstrap's own Monte Carlo error at B=10,000 is about 0.001, bigger than that 0.0002 margin, so another seed could flip it. And a t-interval with 7 degrees of freedom gives about [−0.164, +0.034], so the honest miss is bigger than it looks.

**2. Stats: anti-conservative in the way that matters.**
- **The fixed-effects (FE) slope is just a rescaled contrast.** The centred clean div values are −0.0102 / +0.0018 / +0.0087, so the slope is about (Mix−USPTO)/Δdiv. Rebuilding gpt2 C4 from the A2 means gives −11.2 vs the −11.10 you report. A1 and A4 add no evidence beyond Mix−USPTO.
- **The real sample size is 3.** The 15 configs share the same 3 datasets. The CIs measure config-to-config spread, not uncertainty about div→CE (cross-entropy).
- **The divs have no error bars.** They come from one Task2Vec run. Percentile bootstraps on 7–8 clusters also under-cover.
- **A5 CIs only reflect which documents were evaluated, not training-seed variance.** Also: if two Mix HF uploads are actually USPTO weights, which checkpoints produced the paper tables? Check.
- Minor: report the 15/0 sign test as p=6.1e-5, not 1e-4.

**3. Framing.** Domain coverage is right but not the only confound. Closeness to the eval set is another: PubMed−USPTO flips sign between C4 and OWT2 (OpenWebText2), which is what proximity predicts, not intrinsic diversity. The honest claim today: *"At matched scale, the USPTO+PubMed mixture beats the better single domain on C4 in 15/15 configs (−0.129 nats [−0.169, −0.094]) and on OWT2 in 10/15. It is also the most diverse dataset, but with one domain pair we cannot attribute the gain to diversity."* Drop "nats per unit div" as an effect size.

**4. Exp 14 identification: the sweep can't separate diversity from coverage.** In a sweep over p alone, div is a fixed function of p. So β only measures how curved CE is in p, and ordinary data-mixing laws already predict a convex curve (Ye et al. 2024, arXiv:2403.16952). That gives β<0 with no diversity mechanism at all. Your VIF (variance inflation factor) >10 check won't catch this: div is concave and roughly symmetric in p, so corr(div, p) is low. **Fix:** at p=0.5, add low-div arms trained only on k-means clusters within each domain, against a high-div arm matched on unique tokens. Use 2 cluster draws × 2 seeds, a binding Task2Vec gap ≥0.012, and drop the p=.10/.90 arms. That's 16 runs at an estimated (unverified) 15–30 min each on 2 GPUs.

**5. The rule isn't fair, and it's biased both ways.**
- **Toward SUPPORTED:** the curvature artifact in 4.
- **Toward NOT SUPPORTED:** "HC3 (a robust standard error) CI includes 0" gets labelled "coverage", which is just absence of evidence. It needs an equivalence bound.
- **The 5-arm bootstrap is mostly degenerate:** 9.8% of resamples have ≤2 distinct arms (the fit is singular) and 48% have exactly 3. The protocol doesn't say how to handle either.
- **Other holes:** HC3 ignores that both seeds in an arm share its div. P2 needs only a point estimate, which is a coin flip. The Task2Vec pools mix documents by count while training mixes by token fraction (USPTO ≈671 vs PubMed ≈294 tokens per document).

**6. Publishability** (assuming the claims are rescoped):
- **arXiv:** GO after rescoping and disclosing the corrupt HF uploads.
- **Stanford SDR (Stanford Digital Repository):** GO-AFTER-FIXES. It's permanent, so deposit only the rescoped version with the checkpoint provenance resolved.
- **TMLR (Transactions on Machine Learning Research):** GO-AFTER-FIXES. Resubmit with the scoped claim plus the fixed Exp 14 result, whichever way it comes out; the "beyond scale" diversity claim isn't supported yet.

**OVERALL: GO-AFTER-FIXES.**
1. Amend Exp 14 with the fixed-p diversity manipulation before any run starts.
2. Rescope the paper's claims to "the mixture beats single domains; div is correlational".
3. Find out which checkpoints produced the paper tables, given the corrupt HF uploads.

This is a single review, not the four independent reviews mega QA calls for. Nothing ran on GPU: no mercury2 GPU is free yet. I wrote the protocol amendment up as a plan that needs your approval: [exp14_protocol_amendment_plan.md](file:///Users/brandomiranda/.gemini/antigravity-cli/brain/98789737-002f-4921-bc71-d7784f6e167f/exp14_protocol_amendment_plan.md).

Next steps:
- [p 10/10] Approve the amendment and commit it before any GPU frees up.
- [p 9/10] Audit the checkpoints behind the paper tables.
- [p 7/10] Rewrite the paper's claims.

**TLDR-end:** [beyond-scale-div-coeff: Exp 13/14 QA]
