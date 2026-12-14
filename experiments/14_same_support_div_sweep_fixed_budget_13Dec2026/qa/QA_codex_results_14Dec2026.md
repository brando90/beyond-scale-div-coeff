1. **AMBIGUOUS is compulsory.** I verified the rule against commit `a2e9682`. Both manipulation gaps fail (−0.01928, +0.00961 versus ≥0.012). Both alternative verdicts require passage.  
   Even ignoring that requirement, 2/4 positive contrasts and the C4 interval [−0.507, +0.367] satisfy neither alternative. Relabeling LOW/HIGH retrospectively would violate A1.

2. **The main arithmetic checks out.** I replayed the script against the archive and reproduced all 72 evaluation means.   
   **Pseudoreplication:** four seed pairs represent only two subset draws. The nominal t₃ intervals risk substantial undercoverage. Draw-level C4 means are −0.3049 and +0.1653.  
   A1 also has overlapping verdicts. With successful manipulation, positive WikiText and a C4 interval [0.008, 0.012], both apply. The script silently prioritizes SUPPORTED. An upper bound below +0.02 establishes exclusion of meaningful benefit, not equivalence. Missing manipulation files also masquerade as failures.

3. **Honest disclaimer, misleading probability.** Both Spearman correlations reproduce at −1, and C4 Pearson r = −0.99395.  
   Exactly 1/24 is correct for a specified direction under uniformly random, untied rankings. Two-sided is 2/24 = 0.0833. Neither is a defensible significance claim here given post-hoc selection, nonexchangeable arms and correlated outcomes.  
   HIGH0/HIGH1 reverse diversity order in 279/2,000 paired batch-bootstrap replicates. Delete the probability sentence.

4. **Paper claim:** At 44.9M parameters and 49.97M training tokens, the balanced mixture reduced C4 cross-entropy versus PubMed by 0.105 nats across two seeds. Diversity causality remains unresolved.  
   **Important confound:** replaying the sampler gives 40.85M distinct target positions for the mixture versus 33.93M for either endpoint.  
   **Overnight:** Preregister six fresh, topic-matched subset pairs at fixed composition and unique-token budget. Screen by Task2Vec, confirm ≥0.012 independently before training, use one paired seed per draw and analyze at draw level. Estimated seven hours on two A4000s, including two measurements per arm.

**OVERALL: AGREE with AMBIGUOUS**

**Top three fixes to `results.md`**

1. **[p 10/10]** Label t₃ intervals nominal and report draw means. Remove causal explanations of topic effects.
2. **[p 9/10]** Correct realized primary fractions to 0.50070–0.50245, PubMed Δ to +0.4055 and USPTO to +0.2005. Disclose that the probe truncates decoded windows to 128 tokens.
3. **[p 9/10]** Remove the chance-probability claim and disclose unequal sweep exposure.

**TLDR-end:** [Beyond Scale: Exp 14 A1] Verdict survives. Four-provider mega-QA remains incomplete under read-only restrictions. No files edited.
