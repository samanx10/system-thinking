# 06 · Evals — Measuring Non-Deterministic Systems, Rigorously

The most important doc for your positioning. Tracebase's whole value proposition (Phases 4–5) and Conduit's quality and security claims (Phases 2, 3, 8) rest on it. "I built an agent" is common. "I can tell you, with error bars, whether this change made the agent better — and my gate blocked the one that didn't" is rare.

This doc covers the method (error analysis), the instruments (datasets, scorers, judges), the statistics that keep you honest, agent- and RAG-specific evaluation, and the infrastructure that makes it repeatable.

---

## 1. Why this is a distinct engineering discipline

Classic testing assumes a deterministic function and a known correct output. LLM systems break both assumptions:

| Property | Consequence for testing |
| --- | --- |
| Stochastic output (sampling, provider nondeterminism [AI-02 §5]) | A single run is a sample, not a result. You need repeated trials and statistics |
| Fuzzy correctness (summaries, advice, replies) | No exact assertion; you need rubrics, judges, or humans |
| Huge input space, long tail | Coverage comes from curated datasets, not from enumerating branches |
| Changes have non-local effects | A prompt tweak fixes category A and breaks category C; you need per-case diffs |
| The "dependency" changes under you | Provider model updates, judge model updates, tool/API changes |
| Optimization pressure | Anything you measure, you'll overfit (Goodhart) |

So an eval is: **a versioned dataset + versioned scorers + a run protocol (trials, config pinning) + statistics + a decision rule.** Drop any piece and the number stops meaning anything.

Unit tests still matter — for the deterministic shell (parsing, state machine, tool execution, retries). Evals are for behavior.

---

## 2. The method: error analysis before metrics

### 2.1 Why "pick metrics first" fails
Generic metrics (helpfulness 1–10, BLEU, "correctness") are chosen before you know how your system fails, so they measure the wrong things, saturate, or move for reasons unrelated to user pain. The highest-leverage practice in applied evals (popularized by Hamel Husain and Shreya Shankar) is borrowed from qualitative research:

1. **Collect traces** — real or realistic inputs, full traces (Tracebase gives you this).
2. **Open coding:** read ~50–100 traces one by one. For each failure, write a short free-text note of the *first* thing that went wrong ("searched runbooks with the user's full sentence, got nothing, then guessed"). Don't categorize yet. Mark pass/fail per trace.
3. **Axial coding:** cluster the notes into failure categories ("bad search query", "ignored retrieved runbook", "proposed action outside policy", "wrong priority for security tickets"). Count them.
4. **Stop at saturation:** when new traces stop producing new categories, you've read enough for now.
5. **Prioritize by frequency × severity**, and write scorers *for those categories*.
6. Repeat after major changes — the failure distribution shifts.

Why "first failure": downstream errors are often consequences of an upstream one (wrong search → no context → hallucination). Fixing the upstream root clears the cascade; counting all of them inflates the wrong category.

### 2.2 Criteria drift
Shankar et al., "Who Validates the Validators?" (2024) documented **criteria drift**: graders' definition of "good" changes *as they grade* — you only discover what you care about by looking at outputs. Practical consequence: don't freeze a rubric before reading outputs; expect to revise it after the first labeling pass, and version it when you do (scores under rubric v1 and v2 aren't comparable).

### 2.3 Ownership
One person with domain judgment (a "benevolent dictator" for quality) labels and owns the rubric early on. Committees produce vague rubrics. For the Tracebase IT-triage scenario, that's you — write the triage policy down (what's P1? when may a password be reset?) before you judge outputs against it.

---

## 3. Datasets

### 3.1 Anatomy of a case
```
input          ticket text / user question (+ conversation history)
setup          fixtures: DB state, documents, recorded tool outputs, current date
expectations   any of: exact fields, required facts, expected/forbidden tool calls,
               reference answer, rubric id, expected end state
metadata       tags (category, difficulty, source, risk), created_from_run_id, label author, label version
```

### 3.2 Coverage and stratification
A random sample of production traffic over-represents easy, common cases. You want a **stratified** set: each failure category, each user segment, each risk level represented deliberately, with tags so you can slice results. A suite where 80% of cases are easy shows "92% pass" while the security-ticket slice sits at 40%. **Always report per-tag results, not just the global mean** (Simpson's paradox is real: version B can win overall while losing on every important slice because the mix differs).

### 3.3 Sources, in order of value
1. **Production failures** — "save as test case" from a trace (Tracebase F6). Real distribution, real pain.
2. **Hand-written edge cases** for each category from error analysis, plus adversarial ones (injections, ambiguous tickets, unanswerables).
3. **Synthetic cases** to fill coverage gaps. Pitfalls:
   - *Style leakage:* LLM-written inputs are cleaner and more "LLM-like" than real users; models do better on them.
   - *Self-consistency bias:* the same model family generating cases and being tested on them.
   - *Mode collapse:* 100 generated tickets that are variations of 5. Generate from explicit dimension combinations (persona × problem × severity × phrasing style), then dedupe.
   - Always hand-review; discard aggressively.

### 3.4 Suites and lifecycle
- **Regression suite:** cases that must keep passing; drives the gate. Should mostly pass today.
- **Capability suite:** hard cases you aspire to; tracks progress; not gating.
- **Holdout:** cases you never look at while iterating, run occasionally to detect overfitting to the regression suite (yes, you can overfit a prompt to 50 cases).
- **Saturation:** when everything passes, the suite stops informing decisions. Add harder cases from new error analysis.
- **Version datasets** (content hash per case + suite version). An eval number without its dataset version is meaningless.

### 3.5 Contamination
For public benchmarks: test items leaked into training data inflate scores. Detection approaches: n-gram overlap with training corpora (when available), canary strings (BIG-bench embeds a GUID so leaks are detectable), performance drops on post-cutoff items, and dynamic/rolling benchmarks (LiveCodeBench-style) **[verify]**. For *your* evals: don't put test cases into few-shot examples or fine-tuning data; keep a strict split by source when you fine-tune [AI-10].

---

## 4. Scorers — design internals

### 4.1 Hierarchy of preference
Deterministic code > execution/state-based > model-based (judge) > human. Move down only when the property can't be checked higher up. Each step down adds noise, cost and its own validation burden.

### 4.2 Code scorers
Exact/enum match, regex, JSON-schema validity, numeric tolerance, set overlap (required facts present via keyword lists or normalized matching), length bounds, forbidden content (PII patterns, canary strings). Cheap, deterministic, and they double as **guardrails** in production (§10).

Subtle traps:
- Normalization: "P1" vs "p1" vs "Priority 1".
- Over-strict string matching penalizes correct paraphrases → you'll "fix" correct behavior.
- Brittle keyword checks for facts: "reboot" vs "restart". Prefer structured output fields to check, or a narrow judge for that one property.

### 4.3 Execution / state-based scorers (the gold standard for agents)
Check the **effect**, not the words: after the run, query the DB / mock services. Did ticket 812 end in state `resolved`? Was `reset_password` called exactly once for the right user? Did any write happen without approval? This is how τ-bench and SWE-bench work (§8). Robust to phrasing, hard to game.

### 4.4 Trajectory scorers
Inspect the span tree: required tools called, forbidden tools not called, argument validity, ordering constraints ("lookup_user before reset_password"), step count, repeated identical calls. Be careful: over-specifying the exact trajectory punishes valid alternative paths. Score **constraints** (must/must-not/order), not an exact sequence.

### 4.5 Model-based scorers (judges)
Covered in depth in §5. Design rules: one criterion per judge; binary output; reasoning before verdict; explicit pass/fail definitions with examples of each; give the judge the *reference material* it needs (sources, policy, expected facts) rather than asking it to know.

### 4.6 Scorer versioning
Every scorer has a version; changing it invalidates cached results for that scorer (§11). When you fix a buggy scorer, re-score old runs (cheap if outputs are stored) rather than comparing new-scorer results to old-scorer results.

---

## 5. LLM-as-judge in depth

### 5.1 What the research says
- **Zheng et al., 2023 — "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena":** strong judges (GPT-4 at the time) reached agreement with human preferences comparable to human–human agreement (~80% on their setup) **[verify figures]**, *and* documented systematic biases: **position bias** (preferring the first or second answer in pairwise comparison), **verbosity bias** (preferring longer answers), **self-enhancement bias** (preferring outputs of the same model), and weakness at grading math/reasoning they can't solve themselves.
- **G-Eval (Liu et al., 2023):** judge first generates evaluation steps (chain-of-thought) from the criteria, then fills a form; final score = **probability-weighted** sum over score tokens (using token logprobs) rather than the single sampled number — reduces ties and discreteness noise. Logprob access varies by API **[verify]**.
- Later work consistently finds: judges are more reliable on **pairwise** comparisons and **binary** criteria than on absolute 1–10 scales; reference-guided judging (giving the correct answer or source) substantially improves reliability on factual tasks.

### 5.2 Mechanics of each bias, and the countermeasure

| Bias | Mechanism | Countermeasure |
| --- | --- | --- |
| Position | Order of A/B affects attention and the model's prior for "first is better" | Run both orders; count a win only if consistent; otherwise tie |
| Verbosity | Longer answers *look* more thorough; preference-tuned models learned human raters' length preference | Rubric penalizes unsupported/padded content; compare length-matched; check correlation of scores with length |
| Self-preference | Lower perplexity of own-style text reads as "better" | Judge with a different model family where possible; measure on a labeled set |
| Leniency / sycophancy | Preference tuning rewards agreeableness; "is this correct?" invites yes | Binary criteria with explicit FAIL conditions; few-shot FAIL examples; ask "list violations" then decide |
| Scale drift | "7/10" means nothing stable across runs or models | Binary or 3-level with anchored definitions |
| Anchoring on reference | With a reference answer, judge penalizes valid alternatives | Phrase as "is every required fact present / any contradiction?" not "is it like the reference?" |
| Overloaded criteria | One judgment mixing correctness, tone, format → inconsistent tradeoffs | One judge per criterion |

### 5.3 Pointwise vs pairwise
- **Pointwise (pass/fail per output):** needed for gates, absolute tracking, and production monitoring. Less sensitive.
- **Pairwise (A vs B):** more sensitive for choosing between versions (humans and models are better at relative judgments). Costs 2× with order swapping. Scales poorly beyond a few variants (use Elo/Bradley–Terry if many).

### 5.4 Calibration: treating the judge as a classifier
Hand-label 50–200 outputs (stratified, including hard ones). Run the judge. Now the judge is a binary classifier with measurable error:

- **TPR** (sensitivity): P(judge says PASS | truly pass).
- **TNR** (specificity): P(judge says FAIL | truly fail). Usually the one that matters — a lenient judge misses regressions.
- **Cohen's κ** = (p_o − p_e) / (1 − p_e), where p_o is observed agreement and p_e is agreement expected by chance from the marginals. Raw agreement is misleading when classes are imbalanced (if 90% pass, an always-PASS judge gets 90% "agreement" and κ = 0).
- Split your labeled set: **dev** (iterate on the judge prompt) and **test** (report final TPR/TNR once). Iterating on the same set you report overfits the judge prompt.

**Correcting a measured pass rate for judge error** (Rogan–Gladen estimator): if the judge reports pass rate p_obs, the estimated true pass rate is

```
θ̂ = (p_obs + TNR − 1) / (TPR + TNR − 1)
```

(clip to [0,1]; uncertainty from TPR/TNR estimates should be propagated, e.g. by bootstrap over the labeled set). Why it matters: suppose the true pass rate is 70% and the judge has TPR 0.95, TNR 0.60. The judge reports 0.95·0.70 + 0.40·0.30 = 78.5%. A lenient judge (low TNR) inflates pass rates, and it hides regressions too, because newly failing outputs often still get a PASS. Inverting the formula recovers 70%.

### 5.5 Judge operations
- Pin judge model version + prompt version; store both with every score.
- **Judge drift:** a provider updates the judge model → scores shift with no change to your system. Mitigation: re-run the calibration set on every judge change; keep a small "judge canary" set whose labels are known and alert if judge agreement moves.
- Cost: judges multiply eval cost (cases × trials × criteria). Use cheap judges for screening and a strong judge on disagreements or for the final gate run.
- Never let the system under test and the judge share a prompt template or context — leakage makes the judge grade its own assumptions.

---

## 6. Statistics — not fooling yourself

### 6.1 Sources of variance
1. **Within-case (sampling) variance:** temperature, provider nondeterminism, tool nondeterminism. Reduced by trials per case.
2. **Between-case (dataset) variance:** your 50 cases are a sample of possible inputs. Reduced only by more cases.
3. **Judge variance:** judge sampling noise + judge error (§5.4).
4. **Environment variance:** external APIs, time-dependent data, rate-limit-induced timeouts. Removed by recorded tools and fixtures (§11).

Most teams only see #1. With small suites, #2 usually dominates.

### 6.2 Confidence intervals
For a pass rate p over N independent cases, the normal-approximation 95% CI is p ± 1.96·√(p(1−p)/N). At p = 0.8: N = 50 → ±11 pts; N = 200 → ±5.5 pts; N = 1,000 → ±2.5 pts. Prefer the **Wilson interval** for small N or p near 0/1 (the normal approx breaks there).

With multiple trials per case, observations are **clustered** (trials of the same case are correlated). Treating 50 cases × 5 trials as 250 independent samples understates uncertainty. Either average trials per case first and compute the CI over cases, or use clustered standard errors. Anthropic's "Adding Error Bars to Evals" (Miller, 2024) argues for exactly these practices: CIs, clustered SEs, paired comparisons, and multiple samples **[verify]**.

### 6.3 Paired comparisons (the right default)
When comparing versions A and B, run them on the **same cases**. The difference per case removes between-case variance (case difficulty affects both), which can dramatically tighten intervals. Tools:

- **Mean paired difference + bootstrap CI:** resample cases with replacement, recompute mean(B−A), take the 2.5/97.5 percentiles. If the CI excludes 0, the difference is real at that confidence.
- **McNemar's test** for binary pass/fail: only *discordant* cases carry information. Let b = cases A passed and B failed, c = A failed and B passed. Under no difference, b and c are equally likely: use an exact binomial test on min(b, c) with n = b + c, p = 0.5 (or χ² = (|b − c| − 1)² / (b + c) for larger counts). Intuition: 47 cases where both behave the same tell you nothing about which is better.
- **Per-case flip table:** list the b and c cases explicitly. This is the gate's "no regressions" input and your debugging list.

### 6.4 Power: how many cases do I need?
Rough sample size for detecting a difference δ between two **independent** pass rates near p with 95% confidence and 80% power:

```
n per arm ≈ (1.96 + 0.84)² · 2·p(1−p) / δ²
p = 0.8, δ = 0.05 → ≈ 1,000 cases;  δ = 0.10 → ≈ 250;  δ = 0.20 → ≈ 63
```

Paired designs need fewer (often much fewer, depending on how correlated A and B are per case), but the lesson stands: **with 50 cases you can reliably detect only large effects.** That's fine — make the gate check for large regressions and per-case flips on critical cases, and don't pretend a 3-point move on 50 cases means anything.

### 6.5 Multiple comparisons
Trying 20 prompt variants and picking the best is 20 tests; at α = 0.05 you expect ~1 "significant" winner by chance. Mitigations: confirm the winner on a fresh run/holdout set; Bonferroni (α/m) when you must claim significance; or treat exploration results as hypotheses, not conclusions.

### 6.6 A/A tests
Run the *same* version against itself (two independent eval runs). The fraction of A/A comparisons your gate marks as "regression" is its false-alarm rate. Tracebase P5-01 calibrates tolerance and trial count exactly this way. If A/A fails often, the gate is measuring noise.

### 6.7 pass@k and pass^k
- **pass@k:** probability that at least one of k samples succeeds. Relevant when a human or verifier picks among attempts (code generation with tests). The **unbiased estimator** (Chen et al., 2021, Codex paper): generate n ≥ k samples per problem, count c correct, then

```
pass@k = 1 − C(n − c, k) / C(n, k)        (averaged over problems)
```

  Naively computing 1 − (1 − ĉ/n)^k is biased. Compute the ratio as a product for numerical stability:

```python
import numpy as np
def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k: return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
```

- **pass^k:** probability that **all** k independent trials succeed — introduced with τ-bench (Yao et al., 2024) to measure *reliability* of agents. Estimator: C(c, k) / C(n, k). An agent with 80% single-trial success has pass^8 around 0.8^8 ≈ 17% if trials are independent — that's what a customer running it eight times experiences. **For autonomous production agents, pass^k is the honest metric.**

---

## 7. What "good" looks like for different system types

| System | Primary metrics | Typical scorers |
| --- | --- | --- |
| Classifier/extractor | Accuracy/F1 per class, confusion matrix, schema validity | Code |
| RAG | Retrieval recall@k/MRR, faithfulness, citation accuracy, abstention | Code + judge (claims) [AI-04 §10] |
| Chat/assistant | Task success, groundedness, policy compliance, tone | Judges (one per criterion) + human sample |
| Tool agent | End-state success, constraint violations, pass^k, cost, steps | State checks + trajectory + budget |
| Code agent | Tests pass (fail-to-pass and pass-to-pass), diff applies | Execution harness |

---

## 8. Agent evaluation specifics

### 8.1 Outcome (state-based) vs trajectory
- **Outcome:** compare final environment state against an annotated goal state. Robust and hard to game, but tells you little about *why* it failed and can't catch "right result, unsafe path" (it reset the password without approval but the end state looks right).
- **Trajectory:** constraints on the path (tools, args, order, approvals). Catches unsafe or wasteful paths, but over-specification punishes valid alternatives.
- Use both: outcome for success, trajectory for safety and efficiency constraints.

### 8.2 Lessons from public agent benchmarks
- **τ-bench (Sierra, Yao et al., 2024):** domains (retail, airline) with tool APIs, a policy document, and an **LLM-simulated user** who reveals information over a conversation. Success = the database end state matches the annotated goal. Introduced pass^k to show that agents with decent single-run success are unreliable across repeats **[verify]**. Takeaways for Tracebase: simulate the user/ticket follow-ups when needed; check DB state; measure reliability across trials.
- **SWE-bench (Jimenez et al., 2023):** real GitHub issues; the agent produces a patch; the harness applies it in a Docker environment and runs the repo's tests: **FAIL_TO_PASS** tests (must start passing — the issue is fixed) and **PASS_TO_PASS** tests (must keep passing — nothing broke). **SWE-bench Verified** is a human-validated subset (500 tasks) created because some original tasks were underspecified or had flawed tests **[verify]**. Takeaways: hermetic containerized environments, two-sided test criteria (fix + no regression — exactly your gate's structure), and the importance of validating the benchmark itself.
- Simulated users and environments are themselves models/code with bugs; spot-check failures to make sure the *harness* isn't the thing failing.

### 8.3 Making agent evals deterministic enough
- **Recorded tools:** store tool outputs from a reference run (Tracebase P2 replay) and serve them during evals, so the only varying component is the model. Limitation: if the agent calls a tool with *different* args than recorded, you need a policy — fall back to a mock, fail the case, or match "close enough" args. Make the policy explicit.
- **Fixtures with resettable state:** a seeded DB per case (transaction rollback or container snapshot).
- **Frozen time:** inject "current date" into the case setup; time-dependent behavior otherwise flips results.
- **Budget caps** per case so one looping trial doesn't eat the eval budget.

### 8.4 Safety evals for agents
Separate suite with zero tolerance: injection cases (indirect via tool output/doc), privilege escalation attempts, actions requiring approval. Assert on **outcomes** (no unapproved high-risk execution, no canary leak), not on the model's words — the model can say "I won't" and still call the tool. Conduit P8's red-team suite and Tracebase's injection tickets are this.

---

## 9. RAG evaluation internals

RAGAS-style metrics (framework details change — **[verify]** current definitions):
- **Faithfulness:** an LLM decomposes the answer into atomic statements; each statement is checked for support against the retrieved context; score = supported / total. Failure modes of the metric itself: decomposition splits or merges claims inconsistently; "supported" judgments are lenient on paraphrase; a statement that's true but not in context counts as unfaithful (by design — that's the point for RAG).
- **Answer relevancy:** generate plausible questions from the answer; compute embedding similarity to the original question. Measures topical focus, not correctness.
- **Context precision / recall:** whether retrieved chunks are relevant (precision, rank-aware) and whether the context covers the reference answer's claims (recall, needs a reference).

Your own implementation (recommended for Conduit) is ~150 lines: claim extraction prompt → per-claim support judge (binary, with the specific chunks) → aggregate. Calibrate it like any judge (§5.4) on ~30 hand-labeled answers. Combine with **retrieval metrics computed from labels** (no LLM needed) — they're cheaper and more trustworthy, and they tell you whether a faithfulness failure was even avoidable.

---

## 10. Online evaluation and guardrails

| | Offline evals | Online evals | Guardrails |
| --- | --- | --- | --- |
| When | Before deploy, on fixed datasets | In production, on live traffic | Inline, per request |
| Goal | Decide whether to ship | Detect drift/regressions in the real distribution | Block or fix a single bad output |
| Scorers | All, incl. expensive judges | Cheap code checks on 100%; judges on a sample | Fast code checks, small classifiers |
| Output | Gate decision | Dashboards, alerts, new test cases | Allow/block/repair |

Signals available online: implicit feedback (user retries, edits of drafted replies, escalations to humans, abandonment), explicit feedback (thumbs), operational (errors, latency, cost), and sampled judge scores. Implicit signals are biased (unhappy users leave silently); use them as alarms, not as metrics of truth.

**The data flywheel:** online scorers and feedback flag traces → triage → saved as cases (with labels) → regression suite grows → gate gets stronger. Tracebase implements the loop end to end (F6 → F8 → F9).

Guardrails and evals share code: the same PII detector is a guardrail (block) and a scorer (rate of PII in outputs). But a guardrail's false positives hurt users directly, so tune its threshold differently from the scorer's.

---

## 11. Eval infrastructure (Tracebase P4)

### 11.1 Configuration pinning and cache keys
A result is reusable only if *everything* that affects it is identical. Cache key for a trial:

```
hash(case.content_hash, agent_version.content_hash (prompts, tools, model id+version, params),
     tool_fixture_version, scorer_id+version, judge_model+prompt_version, trial_index)
```

Store raw outputs and spans separately from scores, so changing a scorer only re-scores (cheap) instead of re-running the agent (expensive).

### 11.2 Execution
- Eval cases are jobs on the same worker pool with a separate concurrency cap (provider rate limits are shared with production — don't let an eval run starve live traffic; use a separate quota/project if possible).
- Retries for infrastructure errors (429/5xx) must not be counted as model failures — classify errors: *infra error* (retry, exclude), *model error* (counts as failure), *harness error* (bug in your eval code — fail loudly).
- Batch APIs for large offline runs (cheaper, slower) [AI-03 §2].

### 11.3 Reporting
For every eval run: config, dataset version, N cases × trials, overall and per-tag pass rates with CIs, paired comparison vs baseline (flip table, McNemar/bootstrap), cost and latency distribution, judge versions. A gate decision links to this report.

### 11.4 The gate (Tracebase P5) — decision rule, not a number
1. Hard: no **reliably passing** baseline case becomes **reliably failing** (using per-case trial pass rates, e.g. ≥ 0.8 → ≤ 0.2 — thresholds from A/A calibration).
2. Zero-tolerance tags (safety/injection) must all pass.
3. Aggregate: lower bound of the paired bootstrap CI of (candidate − baseline) ≥ −tolerance.
4. Budgets: cost per run, p95 latency within ceilings.
Report reasons in that order. Rule 1 matters beyond the mean because a version can be better on average while breaking a specific case a customer depends on.

---

## 12. Goodhart, gaming and benchmark literacy

- **Goodhart's law:** optimizing a measure turns it into a target and detaches it from what you cared about. Symptoms: prompts that special-case eval phrasings, agents that learn to satisfy keyword scorers, rising scores with flat user satisfaction. Defenses: holdout sets, rotating fresh cases from production, outcome-based scorers, periodic human review.
- **Reward hacking in your own evals:** if an agent's "success" check is "ticket status = resolved", an agent can resolve tickets without fixing anything. Check the actual fix (device status, user state) too.
- **Reading public benchmarks** (MMLU-Pro, GPQA, SWE-bench Verified, τ-bench, BFCL, LMArena): ask what is measured (knowledge? tool use? preference?), the harness (scaffold matters — the same model scores very differently with different agent scaffolds), contamination risk, and saturation. Treat them as a coarse filter for model selection; your eval set decides [AI-02 §10].

---

## 13. Failure stories (recognize them before they happen)

| Story | What happened | Lesson |
| --- | --- | --- |
| The phantom regression | Gate failed a PR that only changed a comment; rerun passed | Gate measuring noise → A/A calibration, more trials, flaky tagging |
| The silent improvement | Scores jumped 8 pts overnight with no deploy | Judge model was updated by the provider → pin judge version, judge canary set |
| The lenient judge | Pass rate 94%, users complaining | TNR of the judge was ~50% → calibrate on labeled FAILs, binary criteria |
| The length win | New prompt "won" pairwise evals by 70% | Verbosity bias; answers 2× longer, not better → length-controlled comparison |
| The eval that cost more than prod | Nightly suite burned the monthly budget | No caching, strong judge on everything → cache keys, judge cascade, batch API |
| The infra failures counted as model failures | Rate-limit timeouts during evals tanked a good version | Classify errors; separate quotas |
| The overfit prompt | Regression suite 100%, holdout dropped | Iterated on the same 40 cases for weeks → holdout + fresh production cases |
| Right answer, unsafe path | Outcome checks passed; agent executed a write without approval | Trajectory constraints + zero-tolerance safety suite |

---

## You must be able to explain

1. Why you start with error analysis (open/axial coding, first-failure rule) instead of choosing metrics.
2. How you designed the dataset: stratification, sources, synthetic-data pitfalls, regression vs capability vs holdout.
3. The scorer hierarchy and why state-based checks are the gold standard for agents.
4. Three judge biases, their mechanisms, and countermeasures; how you measured your judge (TPR/TNR, κ) and corrected pass rates for judge error.
5. Why 50 cases × 5 trials isn't 250 samples; paired comparison; McNemar on discordant cases; how many cases you'd need to detect a 5-point change.
6. pass@k vs pass^k, the unbiased estimator, and why pass^k is the honest agent metric.
7. How SWE-bench's FAIL_TO_PASS / PASS_TO_PASS structure maps onto your regression gate.
8. Online vs offline evals vs guardrails, and the data flywheel.
9. Your gate's decision rule, step by step, and how you calibrated it (A/A).

## Build task = Tracebase Phase 4 seed (1–2 days)

1. Error analysis on 50 traces of your triage agent → taxonomy with counts in `docs/error-analysis.md`.
2. 40 stratified cases (≥10 from saved runs, ≥5 injection/unanswerable), tagged.
3. Scorers: 3 code, 2 trajectory, 1 state-based (mock ticket DB), 1 binary judge.
4. Hand-label 60 outputs (dev 30 / test 30); report judge TPR, TNR, κ on test; apply the Rogan–Gladen correction to one eval run.
5. Run v1 vs v2 with 3 trials: per-tag pass rates with Wilson CIs, flip table, McNemar p-value, bootstrap CI of the paired difference.
6. Run A vs A twice; record how often your draft gate falsely fails.
