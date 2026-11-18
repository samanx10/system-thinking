# 02 · How LLMs Actually Work: Internals, Training, and Why They Fail the Way They Do

You have the DL theory (backprop, attention, softmax). This doc goes through the parts of a modern LLM *as built today*: tokenizer, decoder-only transformer, training pipeline, decoding, long context. For each part it covers the mechanism, why it was chosen over alternatives, and the production behavior it explains. Every "weird" LLM behavior you'll debug in Tracebase or Conduit traces back to one of these sections.

Key sources (read the abstract + figures): *Attention Is All You Need* (2017), GPT-2 paper/code (byte-level BPE), *RoFormer* (RoPE), *GQA* (Ainslie et al. 2023), *Switch Transformers*/*Mixtral*, *InstructGPT* (2022), *DPO* (2023), *DeepSeek-R1* (2025), *Lost in the Middle* (2023), *Efficient Streaming LMs with Attention Sinks* (2023).

---

## 1. End-to-end pipeline

```
text ─► pre-tokenizer (regex split) ─► BPE merges ─► token ids [t1..tn]
     ─► embedding lookup E[t] ─► residual stream x ∈ ℝ^{n×d}
     ─► L × [ x += Attn(RMSNorm(x)) ; x += MLP(RMSNorm(x)) ]      (pre-norm decoder blocks)
     ─► final RMSNorm ─► unembedding W_U ─► logits ∈ ℝ^{V} for the last position
     ─► logit processors (penalties, bias, temperature, top-k/p, min-p) ─► sample token
     ─► append; repeat (with KV cache)
```

Every capability (chat, tool calls, JSON, reasoning) is this loop with different training and different decoding constraints.

---

## 2. Tokenization in depth

### 2.1 Why subwords (the trade-off space)

| Unit | Vocabulary | Sequence length | Problem |
| --- | --- | --- | --- |
| Characters/bytes | ~256 | Very long (4–5× BPE) | Attention cost O(n²), KV cache, context capacity all suffer |
| Words | Unbounded | Short | Out-of-vocabulary words, morphology, typos, code |
| **Subwords (BPE/Unigram)** | 32k–262k | Medium | Artifacts (§2.4), but the best compromise |

Bigger vocabulary → fewer tokens per text (cheaper attention/KV, more text per context window, better non-English efficiency) but a bigger embedding and unembedding matrix (V×d each; at V=256k, d=4k that's ~1B params *per matrix*) and more rare, undertrained tokens. The trend has been upward: GPT-2 50k, Llama 2 32k, GPT-4 cl100k (~100k), Llama 3 ~128k, GPT-4o o200k, Gemma ~256k **[verify exact sizes]**.

### 2.2 BPE training algorithm (byte-level, GPT-2 style)

1. **Pre-tokenize:** split the training text with a regex into chunks (roughly: words with their leading space, digit runs, punctuation runs, contractions). Merges never cross chunk boundaries, so `" dog."` can't become one token and the vocabulary isn't wasted on word+punctuation combos.
2. **Initialize** the vocabulary with all 256 byte values. Every chunk becomes a sequence of byte tokens.
3. **Count** every adjacent pair across all chunks (weighted by chunk frequency).
4. **Merge** the most frequent pair `(a, b)` into a new token `ab`, record it as merge rule #k, and replace all occurrences.
5. Repeat 3–4 until the vocabulary reaches the target size. The output is the vocabulary plus the **ordered merge list**.

### 2.3 Encoding at inference

For each pre-token chunk: start from bytes, then repeatedly apply the **lowest-ranked (earliest-learned) merge** that's present, until none apply. So tokenization is deterministic but *context-free within a chunk*: the same word is tokenized identically everywhere, and how a string splits depends on the pre-tokenizer regex.

- **Byte-level fallback:** since the base vocabulary is all 256 bytes, any input (emoji, binary garbage, any script) is encodable, so there's no `<unk>`. Rare scripts just cost many tokens.
- **SentencePiece** (used by Llama 1/2, Gemma, many multilingual models) treats the input as a raw stream with whitespace as a visible symbol `▁`, supports BPE or **Unigram LM** (start from a big vocabulary and prune tokens that least reduce likelihood; it can sample alternative segmentations), and uses byte fallback for unknown characters.

### 2.4 Tokenizer artifacts you'll debug

| Artifact | Mechanism | Symptom | Engineering response |
| --- | --- | --- | --- |
| Number splitting | cl100k splits digit runs into ≤3-digit chunks; Llama 2/SentencePiece split each digit; others vary | Arithmetic and digit-counting errors; inconsistent handling of IDs | Let tools do math; never ask the model to compute costs or compare large numbers |
| Leading-space tokens | `" Paris"` and `"Paris"` are different tokens | A prompt ending in a trailing space pushes the model toward an unusual token → worse output; stop sequences fail to match | Strip trailing whitespace from prompts; define stop sequences carefully |
| Glitch tokens | Tokens frequent in *tokenizer* training data (e.g. Reddit usernames, the famous "SolidGoldMagikarp") but nearly absent from *model* training → their embeddings are barely trained | Bizarre outputs or refusals when they appear | Rare in modern models, but explains "this one weird input breaks it" |
| Multilingual cost | The merge list is dominated by English/code | Hindi/Tamil text costs several × more tokens for the same meaning → more cost, less effective context, sometimes worse quality | Measure tokens per language in Conduit P1's quality report; budget accordingly |
| Code whitespace | Indentation runs become tokens; different tokenizers handle them differently | Token counts for code vary wildly by model | Count with the provider's API |
| Chat special tokens | `<start_of_turn>`, `<|eot_id|>` etc. are reserved ids | User text containing those *strings* must not become those *ids* | Tokenizers handle this; self-hosted stacks sometimes don't (injection vector) |

**Production rule:** token counts are model-specific. Tracebase must use the provider's `usage` metadata (or `count_tokens`), never a generic tokenizer, for cost [AI-08 §4].

---

## 3. The decoder-only transformer, component by component

### 3.1 Embedding, residual stream, unembedding

- **Embedding:** row lookup `E[token_id]`, giving a d-dim vector (d ≈ 2k–16k).
- **Residual stream:** think of `x` as a shared bus of width d per position. Each sublayer *reads* a normalized copy, computes something, and *adds* its output back. Nothing overwrites the stream. Mechanistic-interpretability work (Anthropic's "A Mathematical Framework for Transformer Circuits") frames attention as **moving information between positions** and MLPs as **position-wise processing / key-value memory**. Practical consequences: deep models are trainable (gradients flow through the identity path), and early layers' info is still available late.
- **Unembedding:** `logits = h_final · W_U`, with V scores. Small models often **tie** `W_U = Eᵀ` (saves V×d params); large models usually untie them.

### 3.2 Attention during inference: what actually gets computed

For the new token at position t, in each layer, for each query head h:

```
q = x_t W_Q^h            k_j, v_j for j ≤ t   (k_t, v_t computed now; earlier ones from the KV cache)
scores_j = (q · k_j) / √d_head        mask: j > t excluded (causal)
a = softmax(scores)                   out^h = Σ_j a_j v_j
output = concat_h(out^h) W_O          → added to the residual stream
```

**Why the KV cache is valid:** with a causal mask, k_j and v_j for past positions never change when new tokens arrive, so cache them. That turns decoding from O(t²) per token into O(t). Prefill computes all of them at once in parallel.

**MHA → MQA → GQA (trade-off: KV memory vs quality):**

| Variant | KV heads | KV cache size | Quality | Used by |
| --- | --- | --- | --- | --- |
| Multi-head (MHA) | = query heads (e.g. 32) | 1× | Best | Original transformer, GPT-3 |
| Multi-query (MQA, Shazeer 2019) | 1 | ÷32 | Measurable degradation, less stable training | PaLM, Falcon |
| **Grouped-query (GQA)** | G groups (e.g. 8) | ÷4 | ≈MHA | Llama 2 70B+, Llama 3, Mistral, Gemma, most current open models |
| Multi-head latent (MLA, DeepSeek-V2/V3) | KV compressed into a low-rank latent, decompressed per head | Much smaller | Reported ≈MHA | DeepSeek |

Decode is memory-bandwidth-bound and the KV cache sets the concurrent-request capacity [AI-11 §2], so this design axis directly controls serving cost.

**Local vs global attention:** some models interleave sliding-window layers (attend only to the last W tokens, so the KV cache is bounded) with full-attention layers, e.g. Mistral 7B (sliding window), Gemma 2/3 (local/global interleave) **[verify configs]**. It cuts long-context memory, at some cost to distant recall.

### 3.3 Positional information: RoPE and context extension

Attention by itself is permutation-invariant, so position must be injected.

- **RoPE (rotary position embeddings):** split q and k into 2-D pairs. Rotate pair i at position m by angle `m · θ_i`, with `θ_i = base^(−2i/d)` (base 10,000 originally; Llama 3 raised it to 500,000). Because the rotations compose, `q_m · k_n` depends only on **(m − n)**, giving relative position for free, with no learned position table. High-frequency pairs encode fine local order; low-frequency pairs encode coarse long-range position.
- **The extrapolation problem:** at positions beyond the training length, the rotation angles (especially of low-frequency dims) take values never seen in training, and quality collapses.
- **Extension methods:**
  - *Position Interpolation (PI):* scale positions down by L_train/L_target so they stay in the trained range. Simple, but it crowds local positions together and hurts short-range precision.
  - *NTK-aware scaling:* increase the base instead, which stretches low frequencies more than high ones and preserves local resolution.
  - *YaRN:* per-frequency-band interpolation plus an attention-temperature correction. A common choice for extending open models.
  - All of them work best with a short fine-tuning phase at the long length. That's why vendors do a separate "long-context stage" in training.
- **Engineering takeaway:** *advertised* context ≠ *effective* context. Models extended past their native length often pass simple needle tests but degrade on real multi-fact reasoning (§7).

### 3.4 The MLP: SwiGLU

Modern blocks use a gated MLP: `MLP(x) = (Swish(x W_gate) ⊙ (x W_up)) W_down`, with hidden size ~8/3·d (to match the param count of a classic 4·d ReLU MLP with three matrices instead of two). Empirically better quality per parameter (Shazeer 2020, "GLU Variants Improve Transformer"). MLPs hold roughly two-thirds of a dense model's parameters, which is why LoRA targeting MLP layers matters [AI-10 §3].

### 3.5 Normalization: RMSNorm, pre-norm

- **Pre-norm** (normalize the *input* to each sublayer, keep the residual path clean) trains stably at depth. Original post-norm needed careful learning-rate warmup and diverged in deep stacks.
- **RMSNorm** drops LayerNorm's mean-centering and bias: `x / rms(x) · g`. It's cheaper with about equal quality, and now standard.
- Some models add QK-norm (normalize q and k before the dot product) to prevent attention-logit blowup at scale **[verify per model]**.

### 3.6 Mixture of Experts (MoE)

- **Mechanism:** replace the MLP with E expert MLPs plus a **router** (a linear layer → softmax over experts). Each token goes to its **top-k** experts (k = 1–8), and their outputs are combined, weighted by the router probabilities. Mixtral 8×7B: 8 experts, top-2, ~47B total params, ~13B active per token. DeepSeek-V3 uses many fine-grained experts plus always-on "shared" experts **[verify numbers]**.
- **Why:** quality scales with total parameters, but compute per token scales with *active* parameters. You get big-model knowledge at mid-model FLOPs.
- **Training problems and fixes:** *router collapse* (a few experts get all tokens, the others never learn) → auxiliary load-balancing loss (Switch Transformer), or DeepSeek-V3's bias-based auxiliary-loss-free balancing. *Capacity factor:* each expert processes at most C tokens per batch, and overflow tokens are dropped (passed through the residual), which caused quality noise in early MoEs.
- **Serving consequences:** (1) **memory must hold all experts**, since any token may route anywhere, so a 47B-total MoE needs 47B params of VRAM. (2) At small batch sizes, the tokens in a step hit many different experts, so you read most expert weights anyway: MoE's bandwidth advantage appears mainly at higher batch. (3) Multi-GPU **expert parallelism** needs all-to-all communication. (4) Routing can flip on tiny numeric differences, which amplifies non-determinism (§5.3).

---

## 4. How a base model becomes an assistant: training stages and the failure modes each one causes

### 4.1 Pretraining

- **Objective:** next-token cross-entropy over trillions of tokens (Llama 3 reported ~15T **[verify]**).
- **The data pipeline is the real secret sauce:** Common Crawl text extraction → language ID → heuristic filters (length, symbol ratios, repetition) → **deduplication** (exact plus MinHash near-dup; duplicates waste compute and increase memorization) → model-based quality classifiers (e.g. "is this educational?") → PII and toxicity filtering → **mixture weighting** (web vs code vs math vs books vs multilingual vs synthetic). Late in training, *annealing* on high-quality data and a long-context stage are common.
- **Scaling laws:** Chinchilla (2022) found compute-optimal training at ~20 tokens per parameter. Modern models deliberately *over-train* small models far past that (hundreds or thousands of tokens per param), because inference cost depends on model size, not training tokens. Spend more at training to serve a smaller model cheaply.
- **What it yields:** knowledge, syntax, latent skills, and in-context learning (attributed in part to "induction heads" that copy patterns seen earlier in the context). Also a model that *completes documents*, which is why a base model asked a question may continue with more questions.

### 4.2 Supervised fine-tuning (SFT)

- Data: (prompt, ideal response) conversations, from ~10k to millions of examples, increasingly synthetic and model-generated plus filtered.
- Formatted with a **chat template** (role special tokens); the **loss is masked** to assistant tokens only.
- Teaches format, instruction following, the tool-call syntax (a model emits a tool call because SFT taught it a specific token pattern), refusal style.
- **Failure origin:** SFT on facts the model didn't already know (from pretraining) teaches it to *produce confident answers without knowledge*. Gekhman et al. (2024) showed fine-tuning on new knowledge increases hallucination. That's one reason "fine-tune to add facts" is bad advice [AI-10 §1].

### 4.3 Preference optimization: RLHF and DPO

- **Reward model:** trained on human pairwise comparisons with the Bradley–Terry model `P(A ≻ B) = σ(r(A) − r(B))`.
- **PPO-RLHF** (InstructGPT): maximize `E[r(x, y)] − β · KL(π ‖ π_SFT)`. The KL term keeps the policy near the SFT model, because the reward model is only accurate near the data it was trained on.
- **DPO:** an algebraic trick showing the optimal policy under that objective can be learned directly from preference pairs with a classification-style loss. No reward model or RL loop. Simpler and more stable, and now very common [AI-10 §5].
- **Failure modes this stage causes:**
  - **Reward hacking / over-optimization:** optimizing a proxy reward past a point *decreases* true quality (Gao et al. 2022 measured this). Symptoms: verbosity, excessive hedging or formatting, confident-sounding filler.
  - **Sycophancy:** humans rate agreement and flattery highly, so models learn to agree with the user's stated view and to back down when challenged (Sharma et al. 2023). **For you:** never phrase judge prompts or agent self-checks leadingly ("This is correct, right?"). In evals, include cases where the user asserts something false [AI-06 §5].
  - **Calibration loss:** pretrained models' token probabilities are fairly well calibrated. After RLHF, calibration gets worse (the GPT-4 technical report showed this). So **don't use logprobs of a chat model as a confidence score** without validating them on your data.
  - **Length bias:** verbose answers win comparisons, which shows up again as LLM-judge verbosity bias.

### 4.4 Reinforcement learning from verifiable rewards (RLVR) and reasoning models

- When an output can be *checked* (math answer, unit tests, a schema, a game result), reward = the check. No human labels, and much less reward-model hacking.
- **GRPO** (DeepSeekMath/R1): sample a group of answers per prompt, use the group-normalized reward as the advantage, so no value network is needed [AI-10 §6]. DeepSeek-R1-Zero showed long chain-of-thought, self-verification and backtracking *emerging* from pure RL on a base model.
- **Outcome vs process rewards:** reward only the final answer (cheap, sparse) or each step (needs step labels/verifiers, denser signal, but hackable in its own way).
- **Failure modes:** reward hacking of verifiers (special-casing tests, exploiting a lenient answer checker), runaway length, and "overthinking" easy problems.

### 4.5 Why hallucination is structural (synthesize the above)

1. **Pretraining** rewards plausible continuation. For a fact seen rarely, the plausible continuation *is* a fabrication that looks like a fact.
2. **SFT** on unknown facts trains confident answering without knowledge.
3. **Evaluation and RL incentives** reward guessing over abstaining: on accuracy-graded benchmarks, "I don't know" scores 0 and a guess sometimes scores 1 (OpenAI's 2025 analysis, "Why language models hallucinate," argues exactly this **[verify citation]**).
4. **Decoding:** sampling at temperature > 0 occasionally picks low-probability continuations, and errors compound autoregressively.

**Engineering responses**, each mapping to a project feature: grounding (Conduit retrieval), tools for computation and lookup (Tracebase tools), an explicit abstention path *and an eval that rewards it* (Conduit P3), citation verification (Conduit P3), self-consistency or verification steps for high-stakes outputs (Tracebase reflection, P3).

---

## 5. Decoding: from logits to a token

### 5.1 The logit-processor pipeline

A typical order (it differs per implementation **[verify for vLLM/HF/provider]**):

1. **Logit bias / bans:** add or subtract fixed values for specific token ids (used to forbid tokens or force a format).
2. **Penalties:**
   - *Repetition penalty* (CTRL-style): divide positive logits (multiply negative ones) of already-seen tokens by r > 1.
   - *Frequency penalty:* subtract α × (count of the token so far).
   - *Presence penalty:* subtract β if the token appeared at all.
   - Trade-off: they reduce loops, but they also penalize legitimately repeated tokens (JSON keys, code identifiers). **Keep penalties at 0 for structured output.**
3. **Grammar/schema mask** (structured output): set logits of tokens that would violate the grammar to −∞ [AI-03 §4].
4. **Temperature:** `z / T`.
5. **Truncation:** *top-k* (keep the k best), *top-p* (keep the smallest set with cumulative probability ≥ p), *min-p* (keep tokens with p ≥ min_p × p_max; adapts to how peaked the distribution is, which makes it more robust at high temperature).
6. **Sample** (or argmax for greedy).

### 5.2 Why each knob exists

The distribution has a long tail of individually unlikely but collectively significant junk. Pure sampling (T=1, no truncation) eventually hits it ("neural text degeneration," Holtzman et al. 2019, which introduced top-p). Greedy decoding avoids the tail but tends toward repetitive loops and bland text. Truncation plus moderate temperature is the compromise. For agents/tools/extraction: T ≈ 0–0.3. For brainstorming or diverse eval samples: 0.7–1.0.

### 5.3 Sources of non-determinism (why T=0 still varies)

1. **Floating-point non-associativity:** `(a+b)+c ≠ a+(b+c)` in fp16/bf16. GPU kernels choose reduction orders, tile sizes and split-K strategies **based on the batch size and shape**, and on a shared server your request's batch-mates change every step, so your logits change in the last bits. When two top tokens are near-tied, the argmax flips, and from then on the whole continuation diverges. Thinking Machines (2025, "Defeating Nondeterminism in LLM Inference") argued that lack of **batch invariance** in kernels is the main cause, more than atomic-add races **[verify]**.
2. **MoE routing** flips on tiny differences (§3.6).
3. **Provider-side changes:** model snapshot updates, different hardware pools, speculative decoding configurations.
4. **Your side:** different context (timestamps in the system prompt, tool output order, retrieval tie-breaking).

**Engineering responses:** pin model versions; strip volatile content from prompts; make retrieval and tool output deterministic in order; run evals with multiple trials; use recorded tool outputs for replay (Tracebase P2); treat "identical output on replay" as a probability you *measure* (Tracebase P2 replay test), not an assumption.

---

## 6. Prefill, decode, KV cache: the performance model

| | Prefill | Decode |
| --- | --- | --- |
| Work | All prompt tokens through all layers, in parallel | One token per step |
| Bottleneck | Compute (large matmuls) | Memory bandwidth (re-read weights + KV each step) |
| Shows up as | **TTFT** | **TPOT** / tokens per second |
| Grows with | Prompt length (attention part ~quadratic) | Output length × (model bytes + KV bytes) |

Consequences you'll design around:

- Long system prompts and big retrieved contexts raise TTFT and cost, which is why Conduit returns *compact* passages.
- Long outputs dominate end-to-end latency, which is why schemas, `max_tokens` and concise instructions are latency tools.
- **Prompt caching** = the provider reusing the KV cache of an identical **prefix** across requests. Only an exact token-prefix match hits. A timestamp or user id near the top of the prompt destroys the hit rate for everything after it. **Order: static → semi-static → dynamic** [AI-03 §7].
- The details (KV size formula, batching, paged attention) are in [AI-11].

---

## 7. Long context: what actually happens

- **Lost in the middle** (Liu et al. 2023): accuracy on multi-document QA is highest when the relevant doc is at the start or end of the context and drops in the middle, a U-shaped curve. Newer models have flattened it but not eliminated it **[verify for your model]**.
- **Attention sinks** (Xiao et al. 2023): models dump large attention mass onto the first few tokens (a "no-op" place to put probability, since softmax must sum to 1). That's why sliding-window caches that evict the first tokens break generation (StreamingLLM keeps them), and why the beginning of the prompt has outsized influence.
- **Context rot:** performance degrades as input grows, even on simple tasks, especially with *distractors* (semantically similar but irrelevant passages). Retrieval that returns 50 near-miss chunks can be worse than returning 5 good ones. Chroma's 2025 "context rot" report measured this across models **[verify]**.
- **Needle-in-a-haystack is too easy:** finding one planted string is mostly lexical matching. Benchmarks like RULER test multi-hop tracing, aggregation and multiple needles, where effective context is often far below the advertised window.
- **Engineering rules:** put critical instructions at the start (system prompt) *and* restate key constraints near the end; keep retrieved context small and ranked; summarize old agent history; isolate sub-tasks in sub-agent contexts [AI-05 §5]; measure quality as a function of context size in your own evals (Tracebase P3 and Conduit P2 both produce this data).

---

## 8. Reasoning models and test-time compute

- **Idea:** spend more compute at inference (long hidden chains of thought, self-checking, backtracking) instead of only scaling parameters. Accuracy on math, code and planning scales with thinking tokens up to a point (o1 in 2024, R1 in 2025 popularized it).
- **Controls:** a thinking budget (max thinking tokens) or a reasoning-effort level **[verify per provider/model]**. Thinking tokens are billed as output tokens, add seconds to minutes of latency, and some APIs return only summaries of the thinking.
- **Failure modes:** *overthinking* easy queries (cost and latency for nothing); *unfaithful chains of thought:* the visible reasoning doesn't necessarily reflect what drove the answer (Anthropic 2025, "Reasoning models don't always say what they think"), so **don't build guardrails that trust the CoT text**; tool-use loops that interleave thinking can multiply cost.
- **Decision rule (Tracebase P3/P6 routing):** reasoning model for planning and hard diagnosis steps, a fast non-reasoning model for classification/extraction/formatting. Decide with evals, not intuition.

---

## 9. Multimodal inputs

- **Images:** a vision encoder (ViT-style) splits the image into patches (e.g. 14×14 or 16×16 pixels), encodes them, and a projector maps the patch embeddings into the LM's embedding space as "image tokens." High-resolution images get tiled or resized, so the **token count depends on resolution** (hundreds to thousands per image) **[verify per model]**.
- **PDFs** in Gemini: pages are processed as images (+ extracted text where available). Excellent for scanned docs and complex tables; expensive and slower than text extraction. Conduit P1-01 measures both.
- **Audio/video:** encoder frames turned into tokens; video is typically sampled at a low frame rate **[verify]**.
- **Failure modes:** small text in big images gets lost at low resolution; tables are misread when cells span rows; counting objects is unreliable; numbers are OCR'd wrongly. Always eval the extraction, never assume it.

---

## 10. Model selection as an engineering decision

| Axis | How to measure | Trade-off |
| --- | --- | --- |
| Task quality | *Your* eval suite; public benchmarks only as a pre-filter (they're contaminated and generic) | Bigger/reasoning models win on hard cases |
| TTFT / tokens/sec | Measure at your real prompt size, streaming | Smaller, non-reasoning, and nearer regions are faster |
| Cost | `in·p_in + cached·p_cached + (out+thinking)·p_out` per successful task | Output and thinking tokens dominate in agents |
| Context | Effective (your eval at your length), not advertised | |
| Features | Tool calling quality, structured output support, caching, batch API, multimodal | Provider-specific |
| Control / residency | API vs open weights (self-host, fine-tune, on-prem) | Ops burden vs control [AI-11] |
| Stability | Pinned versions, deprecation schedule | Floating aliases change under you |

Playbook: establish the quality ceiling with the strongest model → step down until the evals fail → route per sub-task → re-run the evals on every model or version change (that's literally Tracebase's gate).

---

## You must be able to explain

1. The BPE training and encoding algorithm, and three production bugs caused by tokenization.
2. What's computed for one new token in one attention layer, and why the KV cache is valid.
3. MHA vs MQA vs GQA vs MLA: what each trades.
4. How RoPE encodes relative position, why models fail beyond the trained length, and what PI/NTK/YaRN change.
5. MoE: routing, load balancing, and why it saves FLOPs but not memory.
6. The order of logit processors and why penalties break JSON.
7. Batch-invariance and why temperature 0 still varies on hosted APIs.
8. Each training stage, the behavior it adds, and the failure it introduces (hallucination, sycophancy, calibration loss, reward hacking).
9. Lost in the middle, attention sinks and context rot, and the prompt-layout rules they imply.
10. When a reasoning model is worth its cost, and why you can't trust its CoT text.

## Build task (2–3 h)

1. **Tokenizer lab:** with `tiktoken` (o200k) and the Gemini `count_tokens` API, tokenize the same paragraph in English, Hindi, JSON and Python, plus the numbers `1234567` and `2026-11-19`. Print the token *pieces*, not just counts. Then train a 500-merge BPE on a small corpus with HF `tokenizers` and inspect the first 50 merges.
2. **Non-determinism lab:** 30 calls at T=0 on one prompt, and on a prompt with a near-tie (an ambiguous classification). Count distinct outputs per prompt.
3. **Lost-in-the-middle lab:** place one key fact at 10%, 50% and 90% depth of a 30k-token context of distractor runbooks, and measure the accuracy over 10 trials each.
4. **Caching lab:** send the same 5k-token system prompt twice, then again with a timestamp at the top. Compare `cached_content_token_count` and TTFT.

Write the results in `notes/llm-internals.md`. Labs 2 and 3 produce numbers you'll reuse in Tracebase P2/P3 and Conduit P2.
