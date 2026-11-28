# Literature review: data diversity and related data-quality measures

Review date: 2026-11-28. Scope is the TMLR manuscript in `paper_latex/TMLR_2026_BeyondScale/` (submission #10746, forum `https://openreview.net/forum?id=3ndFgcqAic`). This file does not edit the paper. BibTeX for every new item is in `new_refs.bib` in this directory. Keys below match that file.

Nothing here was invented to fill a gap. Each paper was checked against an arXiv record, a proceedings or anthology page, OpenAlex, or Crossref, as noted in `new_refs.bib`. Where a venue was only a comment on the arXiv record or an OpenAlex field, the note says so.

## What this review was asked to protect

TMLR reviewers Scgf, 816e, and 4H4L asked for SBERT/BGE plus Vendi baselines, batch-construction controls, valid uncertainty, a GINC falsification, confounder ablations, probe and tokenizer robustness, and compute cost. Those asks are taken from the task brief. The Nov 11 author responses are not in the repo (searched under `experiments/` and by reviewer id), and the OpenReview API returned HTTP 403 for the forum, so this review does not quote the reviews.

A separate agent is covering Finzi et al., "From Entropy to Epiplexity" (arXiv:2601.03220). It is listed once below and is not turned into an experiment.

## How to read the tiers

- **must-cite:** a 2026 TMLR revision that discusses diversity metrics, dedup, or synthetic data looks incomplete without it. Several of these papers cite this manuscript and disagree with its aggregator.
- **should-cite:** belongs in the related-work or baseline discussion. Omitting one of them is survivable if the must-cite set is in.
- **optional:** real, nearby, and not worth a main-text sentence unless that subsection is expanded.
- **already-cited:** in `dmlr_bib_refs.bib` already. Do not add a second entry.

Placement is one of: main related work (`04_related_work.tex`), appendix continuation (`99_appendix.tex`, `related_work_cont`), or a baseline/experiment (Appendix `baseline_metrics`, or a new experiment). "New experiment" means the paper suggests a comparison this manuscript does not yet run.

## Already in the manuscript

Do not re-add these. The diversity-metric paragraph already cites GAN precision/recall (Sajjadi et al. 2018, Kynkäänniemi et al. 2019, Simon et al. 2019, Naeem et al. 2020), random network distillation (Fowl et al. 2020), the Vendi Score (Friedman and Dieng, arXiv:2210.02410, cited as `friedman2022vendi`), distinct n-grams (Li et al. 2016), and, in the baseline appendix, Sentence-BERT (Reimers and Gurevych 2019) as an embedding this paper did not actually run.

The data-curation paragraph already cites SemDeDup and the cluster-pruning follow-up (Abbas et al.), D4 (Tirumala et al.), DoReMi (Xie et al. 2023), DSIR (Xie et al. 2023, keys `dsir` and `xie2023data`), LESS (Xia et al. 2024), LIMA (Zhou et al.), FineWeb, RefinedWeb, Dolma, DataComp-LM, neural data pruning (Sorscher et al.), The Pile, SlimPajama (blog post), and Chen et al. 2024 on synthetic-data diversity (`chen2024diversity`, arXiv:2410.15226). In-context learning citations are Xie et al. (GINC), Shin et al., and Chan et al. Task2Vec, the earlier diversity-coefficient paper (`curse_low_div`), and the information-complexity line (Achille et al.) are cited in the method and appendix.

Two venue cleanups, not new papers: OpenAlex lists the Vendi Score as TMLR 2023, while the bib entry is the 2022 preprint (`friedman2023vendi` in `new_refs.bib` is only a reminder). The baseline appendix says the reported embedding experiment used GPT-2, not SBERT.

## The paper that changes the related-work section

Su, Wegmann, Ploeger, and Nguyen, "Measuring Data Diversity with Embeddings: A Taxonomy and Benchmark for Diversity Measures" (EMNLP 2026, arXiv:2610.24888, Anthology `2026.emnlp-main.489`) cite this manuscript by name. They place the diversity coefficient with mean pairwise cosine distance, which they also call self-cosine similarity (Tevet and Berant 2021; Zhang et al. 2024; Miranda et al. 2025). On their benchmark, mean pairwise distance is the popular measure and a weak one: it is outperformed by Vendi at q=1, Rényi kernel entropy, and graph entropy, and their practical recommendation is "do not use mean pairwise distance." Rankings also move when the encoder changes (MiniLM vs. Qwen3-Embedding vs. E5).

That citation is fair about the aggregator and incomplete about the representation. The diversity coefficient is the expected cosine distance between Task2Vec embeddings of *batches* (diagonal of a Monte Carlo Fisher after a last-layer fine-tune). Su et al. evaluate the same style of average on *sentence* embeddings. They do not run a Fisher probe. The revision should say that explicitly, cite the benchmark, and then run the coefficient on a variety/balance/disparity test of the kind they define. If Task2Vec-batch distance succeeds where sentence-level mean pairwise distance fails, that is the defense. If it fails, the claim has to be scoped to the component it actually tracks.

Their three-way split (Stirling's variety, balance, and disparity, as used by Su et al.) is also the right language for the GINC section. Latent-concept count is variety. Repeating one concept is balance. Moving concepts apart in representation space is disparity. The current GINC plots vary concept count and vocabulary size, which mixes variety with a surface factor.

## Master table

Links are arXiv unless a proceedings URL is the better handle. "Exp." is whether the paper suggests a comparison that is not already in the manuscript.

| Tier | Key | Year | Paper | Link | Where | Exp. |
| --- | --- | --- | --- | --- | --- | --- |
| must | `su2026embdiv` | 2026 | Measuring Data Diversity with Embeddings (EmbDivBench) | https://arxiv.org/abs/2610.24888 | Main, diversity metrics | Yes |
| must | `nguyen2025datadiversity` | 2025 | We Need to Measure Data Diversity in NLP | https://arxiv.org/abs/2505.20264 | Main, one sentence; appendix | No |
| must | `zhao2024measure` | 2024 | Position: Measure Dataset Diversity, Don't Just Claim It | https://arxiv.org/abs/2407.08188 | Main, one sentence | No |
| must | `mironov2025axioms` | 2025 | Measuring Diversity: Axioms and Challenges | https://arxiv.org/abs/2410.14556 | Appendix | No |
| must | `pasarkar2024vendi` | 2024 | Cousins of the Vendi Score | https://arxiv.org/abs/2310.12952 | Main, next to Vendi | Yes |
| must | `tevet2021evaluating` | 2021 | Evaluating the Evaluation of Diversity in NLG | https://arxiv.org/abs/2004.02990 | Main, diversity metrics | Yes |
| must | `yang2025novelsum` | 2025 | Measuring Data Diversity for Instruction Tuning (NovelSum) | https://arxiv.org/abs/2502.17184 | Main or appendix; baseline | Yes |
| must | `zhu2025dcscore` | 2025 | Measuring Diversity in Synthetic Datasets (DCScore) | https://arxiv.org/abs/2502.08512 | Appendix; baseline | Yes |
| must | `lee2022dedup` | 2022 | Deduplicating Training Data Makes Language Models Better | https://arxiv.org/abs/2107.06499 | Main, data curation | No |
| must | `muennighoff2023scaling` | 2023 | Scaling Data-Constrained Language Models | https://arxiv.org/abs/2305.16264 | Main, scaling | Yes, cheap score |
| must | `jalali2023rke` | 2023 | Rényi Kernel Entropy (NeurIPS) | https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f5c5cd01b864d53cc5fa0a3472e152e-Abstract-Conference.html | Main, next to Vendi | Yes |
| must | `yu2022datadiversity` | 2022 | Can Data Diversity Enhance Learning Generalization? | https://aclanthology.org/2022.coling-1.437/ | Appendix; baseline | Yes |
| must | `shumailov2024collapse` | 2024 | AI models collapse when trained on recursively generated data | https://doi.org/10.1038/s41586-024-07566-y | Main, one sentence | Yes, small loop |
| should | `xiao2024cpack` | 2024 | C-Pack / BGE | https://arxiv.org/abs/2309.07597 | Baseline appendix | Yes |
| should | `chen2025m3` | 2024/25 | M3-Embedding (BGE-M3) | https://arxiv.org/abs/2402.03216 | Baseline, only if M3 is used | Yes |
| should | `wang2022e5` | 2022 | E5 embeddings | https://arxiv.org/abs/2212.03533 | Baseline appendix | Yes |
| should | `wang2024llmembed` | 2024 | Improving Text Embeddings with LLMs | https://arxiv.org/abs/2401.00368 | Optional stronger encoder | Yes |
| should | `liu2025regmix` | 2025 | RegMix | https://arxiv.org/abs/2407.01492 | Main, mixtures | No |
| should | `ye2025mixinglaws` | 2025 | Data Mixing Laws | https://arxiv.org/abs/2403.16952 | Main, mixtures | No |
| should | `liu2025quadmix` | 2025 | QuaDMix | https://arxiv.org/abs/2504.16511 | Main, quality vs diversity | Yes, score only |
| should | `wettig2024qurating` | 2024 | QuRating | https://arxiv.org/abs/2402.09739 | Main or appendix | Yes, score only |
| should | `fan2024doge` | 2024 | DoGE | https://arxiv.org/abs/2310.15393 | Appendix | No |
| should | `diao2025climb` | 2025 | Nemotron-CLIMB | https://arxiv.org/abs/2504.13161 | Appendix | No |
| should | `magnusson2025datadecide` | 2025 | DataDecide | https://arxiv.org/abs/2504.11393 | Appendix | No |
| should | `zhou2026repetition` | 2026 | Repetition Mismatch | https://arxiv.org/abs/2606.07597 | Appendix | No |
| should | `su2025nemotroncc` | 2025 | Nemotron-CC | https://arxiv.org/abs/2412.02595 | Appendix | Yes, score only |
| should | `weber2024redpajama` | 2024 | RedPajama | https://arxiv.org/abs/2411.12372 | Appendix | No |
| should | `villalobos2022runout` | 2022 | Will we run out of data? | https://arxiv.org/abs/2211.04325 | Intro or related work | No |
| should | `guo2024linguistic` | 2024 | The Curious Decline of Linguistic Diversity | https://arxiv.org/abs/2311.09807 | Synthetic-data paragraph | Yes, small loop |
| should | `maini2024wrap` | 2024 | Rephrasing the Web | https://arxiv.org/abs/2401.16380 | Appendix | Yes, score only |
| should | `gerstgrasser2024collapse` | 2024 | Is Model Collapse Inevitable? | https://arxiv.org/abs/2404.01413 | Appendix | No |
| should | `dohmatob2024tails` | 2024 | A Tale of Tails | https://arxiv.org/abs/2402.07043 | Appendix | No |
| should | `liu2024deita` | 2024 | DEITA | https://arxiv.org/abs/2312.15685 | Appendix | Yes, only if doing SFT |
| should | `li2024ifd` | 2024 | Instruction-Following Difficulty | https://arxiv.org/abs/2308.12032 | Appendix | No |
| should | `wang2024logdet` | 2024 | Log-det diversity for instruction subsets | https://arxiv.org/abs/2402.02318 | Appendix; optional baseline | Yes |
| should | `fan2025divselect` | 2025 | Diversified file selection | https://arxiv.org/abs/2504.20644 | Appendix | No |
| should | `song2024scalingdiv` | 2024 | Scaling Data Diversity for Alignment Fine-Tuning | https://arxiv.org/abs/2403.11124 | Appendix | No |
| should | `longpre2023flan` | 2023 | The Flan Collection | https://arxiv.org/abs/2301.13688 | Appendix | No |
| should | `esteve2025survey` | 2025 | Survey of diversity quantification in NLP | https://arxiv.org/abs/2507.20858 | Appendix | No |
| should | `shaib2025standardizing` | 2025 | Standardizing the Measurement of Text Diversity | https://arxiv.org/abs/2403.00553 | Appendix | Yes, lexical column |
| should | `zhang2025evaldiversity` | 2025 | Evaluating the Evaluation of Diversity in Commonsense Generation | https://arxiv.org/abs/2506.00514 | Appendix | No |
| should | `su2026embdiversitytool` | 2026 | emb-diversity tool | https://arxiv.org/abs/2607.19848 | Appendix | Yes, use the code |
| should | `han2022semdiv` | 2022 | Semantic diversity of dialogue (Sem-Ent) | https://arxiv.org/abs/2210.05725 | Appendix | No |
| should | `lai2020metrics` | 2020 | Diversity, Density, and Homogeneity | https://arxiv.org/abs/2003.08529 | Appendix | No |
| should | `zhu2018texygen` | 2018 | Texygen / self-BLEU | https://arxiv.org/abs/1802.01886 | Appendix | Yes, lexical column |
| should | `pillutla2021mauve` | 2021 | MAUVE | https://arxiv.org/abs/2102.01454 | Appendix, one sentence | No |
| should | `ethayarajh2022vinfo` | 2022 | V-usable information | https://arxiv.org/abs/2110.08420 | Appendix | No |
| should | `kunstner2019fisher` | 2019 | Limitations of the Empirical Fisher Approximation | https://arxiv.org/abs/1905.12558 | Method or appendix | Yes |
| should | `ethayarajh2019geometry` | 2019 | Geometry of BERT, ELMo, and GPT-2 embeddings | https://arxiv.org/abs/1909.00512 | Appendix | Yes |
| should | `timkey2021rogue` | 2021 | All Bark and No Bite | https://arxiv.org/abs/2109.04404 | Appendix | Yes |
| should | `grattafiori2024llama3` | 2024 | The Llama 3 Herd of Models | https://arxiv.org/abs/2407.21783 | Appendix, one sentence | No |
| should | `obbad2024zipfit` | 2024 | ZIP-FIT (same group) | https://arxiv.org/abs/2410.18194 | Appendix | No |
| optional | `shypula2025divquality` | 2025 | Diversity and quality of LLM outputs | https://arxiv.org/abs/2504.12522 | Only if discussing output diversity | No |
| optional | `zhang2026sftroutes` | 2026 | Diverse SFT traces | https://arxiv.org/abs/2609.33780 | Only if discussing trace diversity | No |
| optional | `wu2026dataoptsurvey` | 2026 | Data Optimization for LLMs: A Survey | https://arxiv.org/abs/2610.33405 | Skip if specifics are cited | No |
| optional | `zhang2026commonsensedata` | 2026 | Synthetic data for diversified commonsense | https://arxiv.org/abs/2603.18361 | Optional | No |
| optional | `ba2026geometric` | 2026 | Dataset diversity from a geometric perspective | https://arxiv.org/abs/2602.09340 | Optional | No |
| optional | `zhu2025whatmatters` | 2025 | What Matters in LLM-generated Data | https://arxiv.org/abs/2506.19262 | Wait; marked ongoing on arXiv | Yes, later |
| optional | `wang2023selfinstruct` | 2023 | Self-Instruct | https://arxiv.org/abs/2212.10560 | Optional | No |
| optional | `xu2024wizardlm` | 2024 | WizardLM / Evol-Instruct | https://arxiv.org/abs/2304.12244 | Optional | No |
| optional | `chen2023alpagasus` | 2023 | AlpaGasus | https://arxiv.org/abs/2307.08701 | Optional | No |
| optional | `lu2023instag` | 2023 | #InsTag | https://arxiv.org/abs/2308.07074 | Optional | No |
| optional | `du2023mods` | 2023 | MoDS | https://arxiv.org/abs/2311.15653 | Optional | No |
| optional | `li2024superfiltering` | 2024 | Superfiltering | https://arxiv.org/abs/2402.00530 | Optional | No |
| optional | `lambert2025tulu3` | 2025 | Tulu 3 | https://arxiv.org/abs/2411.15124 | Optional | No |
| optional | `alemohammad2024mad` | 2024 | Self-Consuming Generative Models Go MAD | https://arxiv.org/abs/2307.01850 | Optional | No |
| optional | `seddik2024synthetic` | 2024 | How Bad is Training on Synthetic Data? | https://arxiv.org/abs/2404.05090 | Optional | No |
| optional | `dohmatob2024strong` | 2024 | Strong Model Collapse | https://arxiv.org/abs/2410.04840 | Optional | No |
| optional | `ge2024bimix` | 2024 | BiMix | https://arxiv.org/abs/2405.14908 | Optional | No |
| optional | `marion2023pruning` | 2023 | When Less is More (perplexity pruning) | https://arxiv.org/abs/2309.04564 | Optional | No |
| optional | `ankner2025perplexity` | 2025 | Perplexed by Perplexity | https://arxiv.org/abs/2405.20541 | Optional | No |
| optional | `sachdeva2024askllm` | 2024 | How to Train Data-Efficient LLMs (Ask-LLM) | https://arxiv.org/abs/2402.09668 | Optional | No |
| optional | `xia2024sheared` | 2023 | Sheared LLaMA | https://arxiv.org/abs/2310.06694 | Skip | No |
| optional | `lin2024rho1` | 2024 | Rho-1 | https://arxiv.org/abs/2404.07965 | Skip | No |
| optional | `mindermann2022rholoss` | 2022 | RHO-LOSS | https://arxiv.org/abs/2206.07137 | Optional, data value | No |
| optional | `selva2025maml` | 2025 | MAML vs pretraining on data diversity (same group) | https://arxiv.org/abs/2501.08506 | Read before any self-cite | No |
| separate | `finzi2026epiplexity` | 2026 | From Entropy to Epiplexity | https://arxiv.org/abs/2601.03220 | One sentence, or none | No |

## Per-paper notes

### Diversity metrics, critiques, and the aggregator

**Su et al. 2026, EmbDivBench (`su2026embdiv`).** Must-cite. They taxonomize 21 embedding diversity measures into distance, geometry, distribution, and graph families, and test whether each recovers variety, balance, and disparity on simulated Gaussians and on English Wikipedia. Mean pairwise distance, the aggregator used here, is not the best measure on that benchmark. Graph entropy is their default single choice, then Vendi at q=1. They also show the encoder matters. Cite in the main diversity-metric paragraph, and point at their finding that sentence-level mean pairwise distance is a weak general-purpose score. The experiment that answers them is to run Task2Vec-batch distance, Vendi, Rényi kernel entropy, and graph entropy on one controlled suite. Code: https://github.com/nlpsoc/EmbDivBench. Companion library: `su2026embdiversitytool` (arXiv:2607.19848).

**Nguyen and Ploeger 2025 (`nguyen2025datadiversity`).** Must-cite, briefly. EMNLP 2025 position paper from the same group: NLP papers claim diversity and then measure it inconsistently. It is the motivation for EmbDivBench. One sentence in the main text is enough.

**Zhao et al. 2024 (`zhao2024measure`).** Must-cite, one sentence. ICML 2024 position paper: dataset papers should measure diversity instead of asserting it. This manuscript is on the right side of that demand, and the citation pre-empts the "you are not the first to care" objection that showed up at ICLR 2025 (reviewer Bhvz).

**Mironov and Prokhorenkova 2025 (`mironov2025axioms`).** Must-cite in the appendix. ICML 2025, on OpenAlex and in Su et al. Axioms for diversity measures (monotonicity, continuity, and related properties) and counterexamples. Su et al. explicitly say their behavioral benchmark and this axiomatic line are complementary. The diversity coefficient has not been checked against those axioms. That is a discussion item, not a new training run.

**Pasarkar and Dieng 2024 (`pasarkar2024vendi`).** Must-cite. AISTATS 2024. Extends Vendi from the Hill number of order q=1 to a family VS_q. q<1 emphasizes rare items; larger q emphasizes common ones. The manuscript argues with a single GPT-2-kernel Vendi configuration that ranks USPTO above C4. A reviewer can say the order q and the kernel were never varied. Run VS_q on the same six datasets, and on the Task2Vec kernel.

**Tevet and Berant 2021 (`tevet2021evaluating`).** Must-cite. EACL 2021. The standard demonstration that NLG diversity metrics (distinct-n, self-BLEU, embedding cosine, and others) disagree with each other and with humans. Su et al. inherit the self-cosine similarity name from this paper. It justifies the manuscript's own finding that n-gram diversity, GPT-2 cosine, and Vendi do not share a ranking, and it should be cited next to that table.

**Jalali, Li, and Farnia 2023 (`jalali2023rke`).** Must-cite. NeurIPS 2023, pp. 9931–9943. No arXiv id was found; the proceedings page was opened. Rényi kernel entropy of order 2 has a closed form, the log of the squared Frobenius norm of the normalized kernel, so it skips the O(n^3) eigendecomposition that the manuscript objects to in Vendi. Su et al. find RKE competitive with Vendi. This is the compute-cost baseline: report wall-clock for n-gram, mean pairwise, RKE-2, Vendi, graph entropy, and the diversity coefficient, with embedding cost separated from aggregation cost.

**Yu, Khadivi, and Xu 2022 (`yu2022datadiversity`).** Must-cite in the appendix. COLING 2022, pp. 4933–4945. There is no arXiv version; the ACL Anthology bib was fetched. They select training subsets with three sentence-embedding scores: max dispersion (sum of pairwise distances), convex-hull volume, and graph entropy, and they report that the more diverse subset generalizes better on sentiment, NER, and language modeling. Graph entropy as used by Su et al. is this measure. Sum of pairwise distances is the diversity coefficient's aggregator up to a constant factor at fixed sample size. Citing them puts the aggregator in a line of work that already connected it to generalization, which is the manuscript's claim.

**Yang et al. 2025, NovelSum (`yang2025novelsum`).** Must-cite. ACL 2025. A systematic comparison of diversity metrics for instruction-tuning data, plus a metric they argue is reliable (NovelSum). This is the instruction-tuning counterpart of the baseline table. If any new baseline is added beyond SBERT/BGE/Vendi, NovelSum is the one instruction-tuning reviewers will ask about.

**Zhu et al. 2025, DCScore (`zhu2025dcscore`).** Must-cite. ICML 2025. Diversity of a synthetic set as how often a kernel classifier assigns each point to itself. Su et al. include it and find it stable across embedding dimension. Relevant because `chen2024diversity` is already cited and talks about synthetic pretraining data; DCScore is the metric paper in that neighborhood.

**Estève et al. 2025 (`esteve2025survey`).** Should-cite in the appendix. arXiv:2507.20858, "A survey of diversity quantification in natural language processing." No proceedings version was verified. Useful as a map; do not cite it in place of the papers above.

**Shaib et al. 2025 (`shaib2025standardizing`).** Should-cite in the appendix. arXiv comment says AACL 2025. A tool and a comparison of text-diversity scores, mostly lexical and surface. Su et al. group it with mean-pairwise users. A column of their scores on the six datasets would answer "you only tried n-grams."

**Zhang, Peng, and Bollegala 2025 (`zhang2025evaldiversity`).** Should-cite in the appendix. ACL 2025. Another "the metrics disagree" paper, aimed at commonsense generation. Same role as Tevet and Berant, newer.

**Han, Kim, and Chang 2022 (`han2022semdiv`).** Should-cite in the appendix. EMNLP 2022 Findings. Sem-Ent, entropy over a semantic clustering of dialogue outputs. Su et al. list it among measures they did not benchmark.

**Lai et al. 2020 (`lai2020metrics`).** Should-cite in the appendix. LREC 2020. Early metrics for a text collection: diversity, density, and homogeneity, including the geometric mean of per-dimension standard deviations that Su et al. still evaluate.

**Zhu et al. 2018 (`zhu2018texygen`).** Should-cite in the appendix as the self-BLEU source. Su et al. list the venue as SIGIR 2018. That DOI was not re-fetched here; the arXiv record (1802.01886) was. Use the arXiv until the SIGIR DOI is checked.

**Pillutla et al. 2021 (`pillutla2021mauve`).** Should-cite, one appendix sentence. NeurIPS 2021 on OpenAlex. MAUVE is a divergence frontier between machine text and human text. It is not a reference-free dataset diversity score. Mention it so reviewers do not think it was ignored, and do not treat it as a drop-in baseline for Table 1 of the baseline appendix.

**Friedman and Dieng, already cited.** Keep the citation. Optionally point the bib entry at TMLR 2023. Do not add `friedman2023vendi` as a second reference.

### Embedding backbones (the SBERT/BGE ask)

SBERT is already cited (`reimers2019sentence`) and was not run. The baseline appendix is explicit that the cosine and Vendi numbers use GPT-2.

**Xiao et al. 2024 (`xiao2024cpack`).** Should-cite as the BGE paper. SIGIR 2024, DOI 10.1145/3626772.3657878, arXiv:2309.07597. C-Pack includes the BGE English encoders reviewers mean by "BGE." Run `bge-large-en-v1.5` or `bge-base-en-v1.5` as a sentence encoder in the baseline table.

**Chen et al. (`chen2025m3`).** Should-cite only if the run uses BGE-M3. arXiv:2402.03216. The arXiv bibtex year is 2025; v1 was posted 2024-02-05. No proceedings version was verified. BGE-M3 is a different model from the original English BGE.

**Wang et al. 2022 (`wang2022e5`) and Wang et al. 2024 (`wang2024llmembed`).** Should-cite if an E5 encoder is added. Su et al. already show that E5 and MiniLM do not rank datasets the same way, which is the reason to report more than one encoder rather than to hunt for a single "correct" one. The 2024 paper is ACL 2024 (arXiv comment) and is the LLM-based embedding line.

**Ethayarajh 2019 (`ethayarajh2019geometry`) and Timkey and van Schijndel 2021 (`timkey2021rogue`).** Should-cite in the appendix next to any cosine-on-embeddings baseline. Contextual embeddings are anisotropic, and a few rogue dimensions dominate cosine. That is a reason the GPT-2 cosine baseline can rank C4 last without the diversity coefficient being wrong, and it is a reason to report whether the ranking survives removing the top principal components. It is not, by itself, a criticism of cosine distance on Fisher diagonals. Those are a different vector.

### Dedup, mixtures, quality, and scaling

**Lee et al. 2022 (`lee2022dedup`).** Must-cite. ACL 2022. Exact and near-exact deduplication of C4 and RealNews improves language models. The manuscript cites semantic dedup (SemDeDup) and D4, and not this paper. It is the standard citation for "dedup changes training." One sentence in the main data-curation paragraph.

**Muennighoff et al. 2023 (`muennighoff2023scaling`).** Must-cite. NeurIPS 2023 on OpenAlex. In the data-constrained regime, repeating data has a predictable, eventually negative, effect, which is the scaling-law version of "unique coverage matters." The diversity coefficient is a candidate measure of that coverage. A cheap addition is to score a corpus and a repeated copy of it: the coefficient should fall as repetition rises, at fixed token budget. That is a batch-construction and scaling check, not a new pretraining run.

**Liu et al. 2025, RegMix (`liu2025regmix`), and Ye et al. 2025, Data Mixing Laws (`ye2025mixinglaws`).** Should-cite in the main mixture sentence that already cites DoReMi. Both are ICLR 2025 by their arXiv comments. They fit mixture weights from small proxy runs. They are not diversity metrics. Cite them as the thing practitioners now do instead of, or in addition to, measuring diversity.

**Zhou et al. 2026 (`zhou2026repetition`).** Should-cite in the appendix. EMNLP 2026, DOI 10.18653/2026.emnlp-main.1713. Small-scale mixture sweeps mis-predict the large-scale optimum when scarce high-quality sources change repetition rate as the budget grows. Semantic Scholar lists it as citing this paper. It is a warning against treating a tiny mixture grid as a diversity result. Pair with DataDecide.

**Magnusson et al. 2025 (`magnusson2025datadecide`).** Should-cite in the appendix. ICML 2025 by the arXiv comment. Which small experiments predict the winning pretraining corpus. Useful if a reviewer says the PubMed/USPTO runs are the wrong scale: the citation supports "small, controlled, and ranked," and it also marks the limit of that argument.

**Liu et al. 2025, QuaDMix (`liu2025quadmix`).** Should-cite. arXiv:2504.16511. Jointly samples for quality scores and domain diversity, instead of filtering quality and then mixing. This is the direct "quality and diversity trade off" citation, next to Textbooks Are All You Need, which is already cited. A web-search snippet calls OpenReview forum `oLxx7OhAb1` an ICLR 2026 withdrawn submission. That page returned HTTP 403 here. Cite the arXiv only.

**Wettig et al. 2024 (`wettig2024qurating`).** Should-cite. ICML 2024 by the arXiv comment. Pairs of quality judgments (writing quality, facts, educational value) select pretraining data. It is a quality metric, not a diversity metric. Cite it so the manuscript cannot be read as claiming diversity is the whole of data quality.

**Fan, Pagliardini, and Jaggi (`fan2024doge`).** Should-cite in the appendix. arXiv:2310.15393. Online domain reweighting by a generalization estimate. OpenAlex lists ICML 2024; the arXiv record has no proceedings DOI.

**Diao et al. 2025 (`diao2025climb`).** Should-cite in the appendix. NeurIPS 2025 by the arXiv comment. Clusters documents and searches a mixture over clusters. That is diversity-aware selection by partition, which is a different object from a scalar diversity coefficient. Cite as related, not as a baseline the coefficient must beat.

**Fan et al. 2025 (`fan2025divselect`).** Should-cite in the appendix as an arXiv preprint only. arXiv:2504.20644, posted 2025-04-29, title "Combatting Dimensional Collapse in LLM Pre-Training Data via Diversified File Selection." Su et al. cite an ICLR 2025 paper with a similar title ("submodular file selection"). The posting date does not match ICLR 2025. Do not cite a proceedings version.

**Su et al. 2025, Nemotron-CC (`su2025nemotroncc`).** Should-cite in the appendix. ACL 2025 by the arXiv comment. Dan Su and colleagues, not the EmbDivBench authors. A refined Common Crawl with classifier ensembles. Worth scoring with the coefficient if the goal is to show quality filters and diversity come apart. No new pretraining is required for that score.

**Weber et al. 2024 (`weber2024redpajama`).** Should-cite in the appendix. NeurIPS 2024 Datasets and Benchmarks by the arXiv comment. The manuscript cites the SlimPajama blog (`cerebras2023slimpajama`) and not the RedPajama paper.

**Villalobos et al. 2022 (`villalobos2022runout`).** Should-cite in the introduction or related work. arXiv:2211.04325. The stock "human text will run out" projection. It motivates measuring diversity once repetition starts. No proceedings version was verified.

**Grattafiori et al. 2024 (`grattafiori2024llama3`).** Should-cite, one appendix sentence, or skip. The Llama 3 technical report describes a large curated mix. The bib entry shortens the author list to "Grattafiori and others"; the arXiv record has the full list. Not a method paper.

**Obbad, Miranda, Schaeffer, Koyejo, and colleagues (`obbad2024zipfit`).** Should-cite in the appendix as same-group related work, not as a diversity metric. arXiv:2410.18194. ZIP-FIT selects data by compression alignment to a target task. It is the group's answer to "selection," while this manuscript is the answer to "measurement."

### Synthetic data and model collapse

**Shumailov et al. 2024 (`shumailov2024collapse`).** Must-cite, one sentence. Nature 631:755–759, DOI 10.1038/s41586-024-07566-y. Training on recursively generated data shrinks the distribution. The preprint is arXiv:2305.17493. The author field in `new_refs.bib` follows the preprint order (Gal before Papernot). OpenAlex lists the published order as Shumailov, Shumaylov, Zhao, Papernot, Anderson, Gal. Check the Nature PDF before camera-ready. Chen et al. 2024, already cited, is the positive result (measured diversity of synthetic data predicts downstream loss). Shumailov is the failure mode. A small experiment is to track the diversity coefficient across a few rounds of generate-and-retrain on a tiny model. That is medium GPU if the model is trained, and low GPU if an off-the-shelf model rewrites a fixed corpus and only the coefficient is computed.

**Guo et al. 2024 (`guo2024linguistic`).** Should-cite. NAACL 2024 Findings. Training on synthetic text reduces measured linguistic diversity. Closer to this manuscript than the image-flavored collapse theory papers, because the quantity is text diversity.

**Maini et al. 2024 (`maini2024wrap`).** Should-cite. ACL 2024, DOI 10.18653/v1/2024.acl-long.757. Rephrasing the web with a language model as pretraining data. A score-only comparison of raw C4 versus a rephrase would show whether the coefficient moves when the surface form changes and the underlying documents do not. That is also a paraphrase robustness check, which the appendix currently argues from a made-up pair of sentences.

**Gerstgrasser, Schaeffer, Koyejo, and colleagues (`gerstgrasser2024collapse`).** Should-cite in the appendix. arXiv:2404.01413. Accumulating real data with synthetic data avoids collapse in their setup. OpenAlex lists no proceedings venue; do not claim NeurIPS. Same group, so a citation is also a disclosure of related work.

**Dohmatob et al. 2024 (`dohmatob2024tails`).** Should-cite in the appendix. ICML 2024 by the arXiv comment. Collapse as a change in scaling laws, driven by tail loss. Optional neighbors, not needed in the main text: `alemohammad2024mad`, `seddik2024synthetic`, `dohmatob2024strong`.

**Zhu et al. 2025 (`zhu2025whatmatters`).** Optional and not ready. arXiv:2506.19262 argues diversity of LLM-generated data matters for fine-tuning and treats collapse as the contrasting failure. The arXiv search record was tagged as ongoing work. Wait.

### Instruction tuning and alignment data

The manuscript is about pretraining diversity. These papers belong in the appendix unless a reviewer asks about instruction data.

**DEITA, Liu et al. 2024 (`liu2024deita`).** ICLR 2024 by the arXiv comment. Selects instruction data on complexity, quality, and an embedding-distance diversity term. The diversity term is a cousin of mean pairwise distance.

**Li et al. 2024 (`li2024ifd`).** NAACL 2024, DOI 10.18653/v1/2024.naacl-long.421. Instruction-following difficulty. Quality/difficulty selection, not diversity.

**Wang et al. 2024 (`wang2024logdet`).** arXiv:2402.02318. Uses a DPP log-determinant as both a diversity measure and a subset objective for instruction tuning. Su et al. also point at an ICLR 2025 workshop version; that PDF was not opened.

**Song et al. 2024 (`song2024scalingdiv`).** LREC-COLING 2024 by the arXiv API comment. Scales the diversity of alignment fine-tuning data. **Longpre et al. 2023 (`longpre2023flan`)** is the Flan collection's task-diversity design, a different paper from the already-cited pretrainer's guide.

Optional and real, one clause each if that paragraph is written: Self-Instruct (`wang2023selfinstruct`, ACL 2023), Evol-Instruct / WizardLM (`xu2024wizardlm`, ICLR 2024; the arXiv bibtex year was a later revision and is stored as 2024), AlpaGasus (`chen2023alpagasus`, preprint only), #InsTag (`lu2023instag`, preprint only), MoDS (`du2023mods`, preprint only), Superfiltering (`li2024superfiltering`, ACL 2024), Tulu 3 (`lambert2025tulu3`, preprint, arXiv year 2025).

### Information theory, Fisher probes, and data value

**Ethayarajh, Choi, and Swayamdipta 2022 (`ethayarajh2022vinfo`).** Should-cite in the appendix. ICML 2022 outstanding paper by the arXiv comment. V-usable information is how much information a computationally bounded observer can extract. It is a data-value measure, not a diversity measure. The right sentence is that usable information and pairwise task distance answer different questions. Pointwise V-information (Lu et al., EMNLP 2023 Findings, arXiv:2310.12300) was verified as an arXiv record during search and is not given its own bib entry; add it only if that sentence needs a second citation.

**Kunstner, Balles, and Hennig 2019 (`kunstner2019fisher`).** Should-cite next to the Fisher definition. NeurIPS 2019 on OpenAlex. The empirical Fisher (expectation under the model's own predictive distribution, which is what Task2Vec and this manuscript compute) is a poor approximation to the true Fisher for natural-gradient optimization. The manuscript uses the diagonal as a fingerprint, not as a preconditioner, so the optimization critique does not automatically transfer. It does mean "the Fisher" in the paper should say "empirical / Monte Carlo Fisher," and a probe ablation (true-label gradient vs. sampled-target gradient, or head-only vs. frozen head) is the experiment a careful reviewer will ask for. That ablation is the probe-robustness ask.

**Mindermann et al. 2022 (`mindermann2022rholoss`).** Optional. ICML 2022. RHO-LOSS selects points that are learnable, worth learning, and not yet learned. Data value, not diversity. Perplexity pruning (`marion2023pruning`, preprint; `ankner2025perplexity`, OpenAlex says ICLR 2025) is the same neighborhood and is easy to confuse with diversity. One sentence of contrast is enough if a reviewer says "why not perplexity."

**Finzi, Qiu, Jiang, Izmailov, Kolter, and Wilson 2026 (`finzi2026epiplexity`).** arXiv:2601.03220, "From Entropy to Epiplexity." A computationally bounded notion of information in data. Another agent is writing that related work. Do not expand it here and do not design an epiplexity experiment in this repo. If the diversity paper cites it at all, one sentence is the right length: epiplexity is about learnable information for a bounded observer, and the diversity coefficient is about variation across batches.

### Papers that cite arXiv:2306.13840

Semantic Scholar returned 24 citing papers for arXiv:2306.13840 on this query (the paper-metadata call itself was rate-limited, so this is the size of that citation page, not an audited total). The ones that engage the metric:

- Su et al. 2026, EmbDivBench, above. This is the one that matters.
- Su et al. 2026, emb-diversity tool, above.
- Zhou et al. 2026, Repetition Mismatch, above.
- Obbad et al. 2024, ZIP-FIT, above. Same group.
- Shypula et al. 2025 (`shypula2025divquality`), arXiv:2504.12522. Preference tuning reduces output diversity; they want diversity judged together with quality. Output diversity, not training-corpus diversity.
- Zhang, Wu, and Li 2026 (`zhang2026sftroutes`), arXiv:2609.33780. Selecting diverse reasoning traces for SFT improves a later RL stage in their setup. A different unit of diversity (solution routes).
- Wu 2026 (`wu2026dataoptsurvey`), arXiv:2610.33405. A single-author survey of data optimization for LLMs. Cite the specific papers instead.
- Zhang, Peng, and Bollegala 2026 (`zhang2026commonsensedata`), arXiv:2603.18361. Synthetic data for diverse commonsense responses. Semantic Scholar names an ACL venue; that page was not opened.

Incidental citations on the same Semantic Scholar page, not reviewed beyond the title and not added to the bib: a Brazilian Portuguese LLM survey, an Earth-observation AGI note, a security-bug-report dataset, BackMATH, HAMMER, the CDT capability framework, a curriculum-learning pretraining paper, an e-commerce product-name paper, a misinformation-edit paper, a temporal knowledge-graph paper, RefineLab (arXiv:2511.06530), and an IEEE Access drug-research survey. They do not change related work.

**Selva, Vittayaareekul, and Miranda 2025 (`selva2025maml`).** arXiv:2501.08506. Same-group follow-up: the title says it compares how MAML and pretraining use data diversity. It was not read past the title, the author list, and the arXiv record. Read it before any self-citation. It is not an independent replication.

No other Task2Vec paper from 2023–2026 turned up, in an arXiv search for Task2Vec plus diversity in the title, that is about natural-language data diversity. The manuscript already cites Achille et al. (Task2Vec), Wallace et al. 2021 ("Can We Characterize Tasks Without Labels or Features?"), and the Achille information-complexity line.

### GINC

No paper was found that falsifies the diversity coefficient on GINC. An arXiv search for GINC together with burstiness and diversity returned nothing. The ingredients of a falsification are already cited or are in Su et al.:

- Xie et al. (already cited) build GINC as a mixture of HMMs, one latent concept each. Concept count is variety.
- Chan et al. (already cited) separate burstiness from the number of classes as drivers of in-context learning.
- Su et al. separate variety, balance, and disparity, and show that a single scalar often tracks only one of them.
- The manuscript's own appendix says token entropy is maximized by uniform noise and is invariant to shuffling.

The experiment is in the next section. It does not depend on a missing citation.

## New experiment ideas

Ranked by how directly they answer a stated TMLR ask or the EmbDivBench citation. Cost is hardware, not calendar time. "Low" means one GPU for embedding or Task2Vec inference on the existing small evaluation sets, no pretraining. "Medium" means one GPU and training of a small model, or a full Task2Vec sweep over many controlled GINC variants. "High" means from-scratch pretraining at the manuscript's existing scale. None of the top five need a high-GPU run.

1. **SBERT, BGE, and E5 baselines, plus Vendi-q, RKE-2, and graph entropy.** Recompute the six-dataset table in Appendix `baseline_metrics` with `all-MiniLM-L6-v2` or SBERT, `bge-large-en-v1.5`, and an E5 encoder. For each encoder report mean pairwise cosine, Vendi at q=1 (and one q≠1), RKE at order 2, and graph entropy. Also compute Vendi and RKE on the *Task2Vec batch embeddings* the manuscript already produces, which is the comparison the appendix currently postpones. Addresses the SBERT/BGE and Vendi asks, the compute-cost ask (RKE-2 is the cheap kernel entropy), and the EmbDivBench objection. GPU: low. One GPU for a few hours of encoding, or CPU for MiniLM. Acceptance impact: highest. This is the comparison reviewers can check against a published benchmark.

2. **Variety, balance, and disparity for the diversity coefficient.** Build five-level sweeps in the sense of Su et al., on text the manuscript already controls. Variety: GINC latent-concept count, other factors fixed. Balance: fixed concepts, skewed mixture weights. Disparity: fixed concepts and weights, increase the separation of the HMM parameters. Report whether the coefficient's ranking matches the sweep, and whether Vendi and graph entropy on sentence embeddings agree. If the coefficient only tracks variety, say so. Addresses EmbDivBench and the "what does the number mean" objection. GPU: medium if every cell is a fresh Task2Vec run; low if the existing GINC embeddings can be reused for the variety axis only. Acceptance impact: highest among scientific (as opposed to checklist) additions, because it is the result Su et al. did not run.

3. **GINC falsification, held-out factors.** Three negative controls at fixed latent-concept count: (a) burstiness, following Chan et al.; (b) a token shuffle within documents, which destroys order and leaves the unigram distribution alone; (c) a paraphrase-style symbol permutation inside one concept. Predict, before running, which factor the coefficient should ignore if it is a latent-concept diversity measure. A coefficient that moves one-for-one with unigram entropy fails. Addresses the GINC falsification ask. GPU: medium for the full grid, low for shuffle-only on data that is already embedded. Acceptance impact: high, and it is the ask that is currently answered only by the positive GINC curves.

4. **Batch-construction controls and a dependence-aware interval.** Sweep batch size, sequence length, number of batches, and disjoint versus overlapping batches, on two corpora that the coefficient currently separates (for example C4 and USPTO). The estimator is a U-statistic: pairs share batches, so an interval that treats pairs as independent is the wrong one. Report a cluster bootstrap that resamples batches, or a delete-a-batch jackknife, next to the interval the paper currently plots. Do this on cached embeddings if they exist. Addresses batch-construction and valid-uncertainty asks. GPU: low if embeddings are cached; medium if Task2Vec is rerun. Acceptance impact: high per GPU-hour, because it is a reviewer checklist item and it does not require new pretraining.

5. **Probe and tokenizer robustness.** Repeat the six-dataset ranking with a second probe family (a small LM whose tokenizer is not GPT-2's) and with two Fisher variants: the manuscript's sampled-target Monte Carlo Fisher, and a frozen-head or true-token gradient. Report rank correlation of the dataset orderings, not just the scalar values. Cite Kunstner et al. for why the empirical Fisher is a specific choice, and Ethayarajh 2019 / Timkey and van Schijndel for why a cosine-on-activations baseline needs a geometry check that the Fisher diagonal might not. Addresses the probe and tokenizer ask. GPU: medium. Several Task2Vec passes, still no pretraining. Acceptance impact: high.

6. **Compute table, folded into idea 1.** Wall-clock and a rough FLOP count, at a few sample sizes, for n-gram diversity, SBERT mean-pairwise, RKE-2, Vendi, graph entropy, and the diversity coefficient. Split "cost to embed" from "cost to aggregate." The manuscript's O(n^3) objection to Vendi should sit next to the O(n^2) RKE-2 number and next to the cost of the per-batch fine-tune, which dominates the coefficient. GPU: low. Acceptance impact: medium on its own, high as a column of idea 1.

7. **Quality is not diversity, score only.** Compute the coefficient on a raw crawl slice, a quality-filtered slice (FineWeb-Edu is inside the already-cited FineWeb paper; Nemotron-CC is `su2025nemotroncc`), a narrow domain (USPTO, already in the paper), and a uniform-token noise set (the manuscript's upper bound). The predicted pattern is that noise scores high, the narrow domain scores low, and the educational filter does not monotonically increase the coefficient. Do not train. Addresses confounders, and it cites QuaDMix and QuRating as the reason to expect a tradeoff. GPU: low. Acceptance impact: medium. The paper already has size, vocabulary-overlap, and domain ablations in `experiments/05_confounding_ablations/`.

8. **Collapse loop, small.** Have a small model rewrite a fixed corpus for two or three rounds (Guo et al., or a toy version of Shumailov et al.). Score each round with the coefficient and with Vendi-on-SBERT. Training the model is medium GPU; scoring an existing synthetic corpus is low. Acceptance impact: medium. Chen et al. 2024 is already the positive citation; this is the negative control.

Not recommended before acceptance: a new from-scratch pretraining grid, an instruction-tuning bake-off against DEITA or NovelSum, and any epiplexity experiment.

## Searches that did not add a paper

- arXiv title search for GINC with burstiness and diversity: no hits.
- arXiv title search for Task2Vec with diversity: the only hit was Selva et al. 2025, above.
- Yu et al. 2022 is not on arXiv. It was found on the ACL Anthology after a title search of arXiv returned nothing.
- Jalali et al. 2023 has a NeurIPS proceedings page and no arXiv id that the author-name search returned. Two later Jalali and Farnia papers (arXiv:2602.14682 and arXiv:2506.10173) are about diversity bias and an RKE guidance method for diffusion. They were not added.
- Pointwise V-usable information (arXiv:2310.12300) was confirmed as an arXiv record and left out of the bib on purpose.
- Fu et al., "Towards Theoretical Understandings of Self-Consuming Generative Models" (arXiv:2402.11778), is marked ICML 2024 in its arXiv comment. The entry was not added; `alemohammad2024mad` covers the phenomenon.
- OpenReview returned HTTP 403 for the TMLR forum and for the QuaDMix forum, so withdrawn-submission status for QuaDMix rests on a search snippet, not on a page this review opened.

## Do not promote these to a proceedings citation without another look

- QuaDMix as an ICLR 2026 paper. Cite arXiv:2504.16511.
- Gerstgrasser et al. as a NeurIPS paper. Cite arXiv:2404.01413.
- Fan et al. 2025 diversified file selection as ICLR 2025. Cite arXiv:2504.20644.
- A TMLR article number for the Vendi Score. The journal is TMLR 2023 on OpenAlex; the article number was not returned.
- The Nature author order for Shumailov et al. The bib uses the preprint order and records the OpenAlex order in the note.
- SIGIR page numbers for Texygen. Su et al. name the venue; the DOI was not re-fetched.
- The ICLR 2025 workshop PDF for Wang et al. 2024 log-det diversity. The arXiv preprint was verified.
