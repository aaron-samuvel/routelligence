# Routelligence: research notes

This page summarises the related work behind Routelligence's design, what was adopted, what was tried and rejected, and why.
Every number quoted from this project comes from the files in `results/`. Numbers from papers are attributed to those papers.

## 1. Problem

A small local model (here `qwen2.5:0.5b`, ~260 ms per answer on CPU) answers many requests correctly, while a larger one
(`llama3.2:3b`, ~2.7 s) is more accurate but about 10× slower. A **cascade** asks the small model first and escalates to the larger model only when
the small model's answer looks unreliable. The two questions are (a) *which confidence signal* to use and (b) *where to put the threshold*.
Most systems answer (b) with a hand-picked number. Routelligence picks it from labelled data so that the accuracy lost by not escalating
stays under a budget ε, with a stated confidence level.

## 2. Related work

| Work | Idea | What we take from it |
|---|---|---|
| **FrugalGPT** - Chen, Zaharia, Zou, 2023 ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176)) | LLM cascades with a learned answer scorer. Reports large cost reductions at matched accuracy on commercial APIs | The cascade structure (cheap → strong, stop when the scorer is confident) |
| **AutoMix** - Madaan et al., 2023 ([arXiv:2310.12963](https://arxiv.org/abs/2310.12963)) | The small model verifies its own answer (few-shot self-verification), and a meta-controller decides whether to escalate | Our `verifier` scorer (the cheap model is asked "is this answer correct? Yes/No" and we read P(Yes)) |
| **Mixture-of-Thought cascades** - Yue et al., 2023 ([arXiv:2310.03094](https://arxiv.org/abs/2310.03094)) | Answer consistency across samples of the weaker LLM as the difficulty signal. Reports performance comparable to the stronger LLM at ~40 % of its cost | Our `consistency` scorer (agreement of N sampled answers with the greedy answer) |
| **Self-consistency** - Wang et al., 2022 ([arXiv:2203.11171](https://arxiv.org/abs/2203.11171)) | Majority vote over sampled reasoning paths | The basis of the consistency signal |
| **Language models (mostly) know what they know** - Kadavath et al., 2022 ([arXiv:2207.05221](https://arxiv.org/abs/2207.05221)) | Token probabilities of large models are reasonably calibrated on multiple-choice questions. P(True) self-evaluation | The motivation for the `logprob` scorer (probability mass of the chosen option letter) |
| **LM cascades: token-level uncertainty and beyond** - Gupta et al., ICLR 2024 ([arXiv:2404.10136](https://arxiv.org/abs/2404.10136)) | Sequence-probability deferral has a length bias. Learned post-hoc deferral rules over token-level uncertainties work better | We score short answers (option letters), where length bias does not arise. For free-form answers we use the length-normalised (geometric-mean) token probability, and a learned rule is future work |
| **RouteLLM** - Ong et al., 2024 ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665)) | *Routers* trained on preference data decide before any model runs | Pre-generation routing is complementary. Our YAML **policy** gives a rule-based version (keyword, regex, length, tenant, header → cheap / strong / cascade) |
| **Hybrid LLM** - Ding et al., ICLR 2024 ([arXiv:2404.14618](https://arxiv.org/abs/2404.14618)) | Quality-aware routing between a small and a large model with a test-time tunable quality level. Reports up to 40 % fewer large-model calls with no quality drop | A per-request "quality knob": our `X-Routelligence-Error-Budget` header |
| **A unified approach to routing and cascading** - Dekoninck, Baader, Vechev, 2024 ([arXiv:2410.10347](https://arxiv.org/abs/2410.10347)) | Proves optimal cascading and routing strategies, and proposes *cascade routing*. Finds that the quality estimator is the critical factor | Supports our focus on comparing confidence signals (AUROC) before tuning anything else |
| **RouterBench** - Hu et al., 2024 ([arXiv:2403.12031](https://arxiv.org/abs/2403.12031)) | Benchmark of routing systems over 405k inference outcomes | Evaluation style: cost vs accuracy curves with an oracle and random baselines |
| **Selective classification for DNNs** - Geifman & El-Yaniv, NeurIPS 2017 ([arXiv:1705.08500](https://arxiv.org/abs/1705.08500)) | Choose a rejection threshold so that the selective risk is guaranteed with high probability | Our calibration is the same pattern ("reject" = escalate), with a different loss (regret) |
| **Learn-then-Test** - Angelopoulos et al., 2021 ([arXiv:2110.01052](https://arxiv.org/abs/2110.01052)), **Conformal risk control** - Angelopoulos et al., 2022 ([arXiv:2208.02814](https://arxiv.org/abs/2208.02814)) | Distribution-free risk control by multiple testing over a parameter grid | Fixed-sequence testing over thresholds, from strict to lenient, stopping at the first failure |
| **Clopper & Pearson, 1934** (*Biometrika* 26(4)) | Exact binomial confidence interval | Upper bound on the regret rate at each threshold |
| **ARC** - Clark et al., 2018 ([arXiv:1803.05457](https://arxiv.org/abs/1803.05457)) | Grade-school science multiple-choice questions (Easy and Challenge sets) | Evaluation data with checkable answers that small CPU models can attempt |

## 3. Design decisions

| Decision | Alternatives considered | Outcome |
|---|---|---|
| **Loss = regret**: 1[kept on cheap ∧ cheap wrong ∧ strong right] | absolute error of kept answers | Regret measures exactly the accuracy the cascade gives up compared with always escalating. `--target error` is available in the CLI |
| **Clopper-Pearson + fixed-sequence scan** | fixed threshold, Wilson bound, Bonferroni over the grid | Same procedure as VeraCache. Gives a stated (1−δ) guarantee under exchangeability without a multiplicity penalty |
| **`logprob` as default scorer** | consistency (+3 cheap calls), verifier (+1 cheap call) | Best AUROC and no extra calls (see §4) |
| **Combining scorers** (mean, product, min, logistic regression with 5-fold cross-fitting over logprob + consistency + verifier; `scripts/eval_combined_scorer.py`) | – | **Rejected.** AUROC 0.746–0.755 vs 0.756 for logprob alone. On the same 50 splits at ε = 5 %, escalation was 71.2–79.5 % vs 71.2 %. At ε = 10 %, product/min combinations escalated about 3 points less, but each needs 3 extra cheap calls and accuracy was 0.2 points lower. No net gain (`results/combined_scorer.json`) |
| **Pre-generation rules as YAML policy** | trained router (RouteLLM-style) | No training data per deployment is needed, and rules are auditable. They are applied before the cascade and can force cheap or strong or change ε per rule |
| **Model-down fallback + circuit breaker** | fail the request | Availability first: if the cheap model is down, the strong model answers (`fallback_strong`). If the strong model is down, the cheap answer is returned and labelled (`fallback_cheap`). After N consecutive failures, a model is skipped for a cooldown |
| **Per-request cost/latency budgets** | none | `X-Routelligence-Max-Cost-Usd` and `-Max-Latency-Ms` stop an escalation that would exceed them (`budget_capped`). Costs use assumed prices |
| **VeraCache for strong calls only** | caching every call | Routing needs the cheap model's token log-probs, which a cache hit cannot provide. The strong answers are the expensive part, so those are what gets cached |
| **Streaming by replay** | token streaming from upstream | The decision needs the complete cheap answer, so the final answer is replayed as SSE chunks. Time-to-first-token equals the decision time |

## 4. Findings from this project (500 ARC questions, real CPU runs)

- AUROC for "cheap answer is correct": logprob **0.756**, consistency 0.711, verifier 0.605. For llama3.2:1b as the cheap model, logprob was 0.626.
- qwen2.5:0.5b beat llama3.2:1b on ARC (57.6 % vs 44.0 %) while being ~2× faster, so the 0.5b → 3b cascade dominates 1b → 3b.
- Calibrated 0.5b → 3b cascade (50 random 50/50 splits): ε = 5 % keeps 30 % of requests on the cheap model at 69.7 % accuracy (strong-only: 70.4 %),
  with mean latency 2.25 s vs 2.70 s and cost −11 % vs strong-only (assumed prices). ε = 10 % keeps 47 % on cheap at 68.2 %.
  Random routing at the same escalation rate is 1.3–3.4 points less accurate (ε = 2 % to 10 %). At ε = 1 %, the procedure correctly reports that the budget cannot be met and always escalates.
- At ε = 5 %, the realised regret exceeded the budget on 8 % of the splits (nominal 5 %). With n ≈ 250 calibration questions per split, this is within sampling noise but worth monitoring.
- The ceiling is far away: an oracle router would reach 80.6 % accuracy at 42.4 % escalation. Better confidence signals are the main lever (Dekoninck et al. reach the same conclusion).

## 5. Open directions

- Learned post-hoc deferral over token-level features (Gupta et al.) once a deployment has logged labels. `routelligence calibrate` already accepts logged `confidence, cheap_correct, strong_correct` CSVs.
- Cascade routing over more than two models (Dekoninck et al.).
- Free-form tasks: the current evaluation is multiple choice, where correctness is exact. Free-form answers need a grader.
