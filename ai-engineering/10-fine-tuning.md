# 10 · Fine-Tuning: SFT, LoRA/QLoRA, Preference Tuning, RL, Distillation

How and when to change model weights, from the mechanisms up. Interviewers probe two things: **judgment** (should you fine-tune at all?) and **mechanism** (what exactly happens inside LoRA, DPO, GRPO, and how each one fails). This doc covers both.

---

## 1. The decision: what each technique can and can't change

Start from what each intervention operates on:

| Intervention | What it changes | Good at | Structurally bad at |
| --- | --- | --- | --- |
| Prompting / few-shot | The conditioning context | Task framing, format, quick iteration | Long brittle prompts cost tokens on every call; limited by context |
| RAG | The context, with retrieved facts | **Knowledge**: private, changing, citable | Behavior and style; skills the model lacks |
| SFT | Weights, imitating demonstrations | Format, style, narrow skills, tool-call conventions, distilling a bigger model | Reliable fact injection; behaviors that are easier to *judge* than to *demonstrate* |
| Preference tuning (DPO/RLHF) | Weights, from comparisons | Tone, helpfulness, refusal calibration, reducing specific bad behaviors | Teaching new knowledge or capabilities |
| RL with verifiable rewards | Weights, from outcome rewards | Reasoning, multi-step problem solving, tasks with checkable answers | Tasks without a reliable verifier (reward hacking) |

**Why fine-tuning is bad at facts (the mechanism):** a fact seen in a few SFT examples gets a small gradient push, so recall is unreliable, and it's entangled with everything else in the weights. There's no provenance (no citations), updating it means retraining, and there's evidence that fine-tuning on *new* knowledge the base model didn't have encourages hallucination: the model learns to confidently produce answers it can't ground (Gekhman et al., 2024 **[verify]**). Use RAG for knowledge and fine-tuning for behavior.

**Prerequisites before any fine-tune:**
1. An eval set and a score from your best prompt (and RAG) baseline, because the fine-tune has to beat it.
2. A clear target (format adherence? accuracy on X? latency/cost at equal quality?).
3. An ops plan: who retrains when the base model updates, where the model is hosted, how versions are gated (Tracebase's gate applies to fine-tuned models too).

**When it's clearly worth it:** high-volume narrow tasks where a small fine-tuned model replaces a big prompted one (10–50× cheaper per call), strict output formats the prompt can't hold, on-prem or air-gapped deployments needing an open model to reach acceptable quality, and specialized tool-use conventions.

---

## 2. Full fine-tuning: why PEFT exists

- **Memory:** ~16 bytes/param for mixed-precision AdamW (weights, grads, fp32 master, two Adam moments; see doc 09 §3) plus activations. An 8B model needs ~130 GB+ before activations, which means multi-GPU with FSDP/ZeRO.
- **Storage/serving:** each fine-tune is a full copy of the weights (16 GB for 8B in bf16). A hundred customers means a hundred full models.
- **Forgetting:** every weight moves, so general capabilities degrade more (§7).

PEFT (parameter-efficient fine-tuning) freezes the base and trains a small number of new parameters. LoRA dominates.

---

## 3. LoRA: the mechanism

### 3.1 The math and why it's shaped this way

For a frozen linear layer `W₀ ∈ ℝ^{d_out×d_in}`:

```
h = W₀x + ΔW x,   ΔW = (α/r)·B·A,   A ∈ ℝ^{r×d_in},  B ∈ ℝ^{d_out×r},  r ≪ d
```

- **Hypothesis** (Hu et al., 2021): the weight *update* needed for adaptation has low intrinsic rank, even though W itself is full rank. Empirically, the updates found by full fine-tuning are dominated by a few directions.
- **Init:** A is random (Kaiming), **B = 0**, so ΔW = 0 at step 0 and training starts *exactly* at the base model's behavior. If both were random, you'd inject noise into a pretrained network on step 0.
- **Gradients:** only A and B get gradients and optimizer states. For d_in = d_out = 4096 and r = 16: 131k params per matrix instead of 16.8M. The optimizer memory is tiny. **Activation memory is not reduced** (backward still flows through the frozen layers), which is why long sequences still OOM with LoRA.
- **α/r scaling:** it decouples the update magnitude from the rank, so changing r doesn't force re-tuning the learning rate (in principle). A common default is α = 2r or α = r.
- **rsLoRA:** with α/r scaling, larger ranks get a *smaller* effective update and learn slowly, so increasing r often doesn't help. rsLoRA scales by α/√r instead, which keeps learning stable as rank grows, so high ranks actually pay off.
- **Merging:** after training, `W = W₀ + (α/r)BA` gives zero extra inference latency. Or you keep the adapters separate for hot-swapping (§11).

### 3.2 Where adapters go

- The original paper put them on attention projections (q, v). Later practice (QLoRA paper onward) found that **targeting all linear layers** (q, k, v, o, gate, up, down) gives noticeably better results at the same parameter budget. The MLP layers hold much of the task-relevant capacity.
- Embeddings/LM head: usually frozen. You'd train them (or use `modules_to_save`) only when adding new tokens (e.g. special tool tokens), because new token embeddings must be learned.

### 3.3 Rank and capacity: the real trade-off

- Typical r = 8–64. Higher rank means more capacity but more overfitting risk on small data.
- **"LoRA learns less and forgets less"** (Biderman et al., 2024 **[verify details]**): on large-scale continued pretraining and instruction tuning in hard domains (code, math), LoRA underperformed full fine-tuning in target-domain gains, *but* preserved base-model capabilities better. The full fine-tuning updates had much higher rank than typical LoRA ranks. **Implication:** LoRA is excellent for narrow behavior/format adaptation with modest data. For absorbing a large new domain (billions of tokens) it's capacity-limited, and full FT or continued pretraining wins.
- Rules of thumb: small data (1k–10k examples), narrow task → r = 8–16. More data or a harder task → r = 32–128 with rsLoRA. Always check the eval, not the train loss.

### 3.4 Variants worth recognizing

- **DoRA:** decomposes W into magnitude (a vector) × direction (a normalized matrix); LoRA updates the direction while the magnitude is trained separately. It mimics full-FT update patterns more closely and is often slightly better at the same rank, at extra training compute.
- **LoRA+:** different learning rates for A and B (B higher), for faster and better convergence.
- **PiSSA / other inits:** initialize A and B from the principal singular vectors of W₀ instead of zero/random.
- **Prefix/prompt tuning, IA³, adapters:** older PEFT methods. Mostly superseded by LoRA for LLMs.

---

## 4. QLoRA: fine-tuning on one consumer GPU

QLoRA (Dettmers et al., 2023) = a frozen base stored in **4-bit**, with LoRA adapters in bf16 trained on top. Three ideas:

### 4.1 NF4 (4-bit NormalFloat)

- Pretrained weights are roughly **normally distributed** around 0. Uniform 4-bit bins (INT4) waste levels in the sparse tails and under-resolve the dense center.
- NF4 places its 16 levels at the **quantiles of a standard normal**, so each level is (roughly) equally likely to be used. That's information-theoretically better for normal data. It's asymmetric, and includes an exact 0.
- **Block-wise quantization:** weights are split into blocks (e.g. 64 values). Each block stores one absmax scale and is normalized into [−1, 1] before mapping to the nearest NF4 level. Small blocks limit the damage from outliers, because one huge weight only ruins the precision of its own block.

### 4.2 Double quantization

The per-block scales are themselves fp32 constants (32 bits per 64 weights ≈ 0.5 bits/param). Quantizing the *scales* to 8-bit (with a second-level scale per 256 blocks) cuts that overhead to ~0.127 bits/param. That matters at the margin when you're trying to fit 8B into 16 GB.

### 4.3 Paged optimizers

Optimizer states use NVIDIA unified memory, so on memory spikes (long sequences) pages get evicted to CPU RAM instead of the GPU OOMing. It trades occasional slowdowns for not crashing.

### 4.4 The compute path and its cost

In forward and backward, each 4-bit block is **dequantized to bf16 on the fly** for the matmul. The 4-bit weights are storage, not compute. Consequences: QLoRA training is **slower** than bf16 LoRA (the dequant overhead), and the gradient flows through the dequantized frozen weights into the bf16 adapters. Quality: the QLoRA paper reports matching 16-bit LoRA on its benchmarks **[verify scope]**. In practice, fine-tune in QLoRA and evaluate the merged model at the precision you'll serve at, because merging LoRA into a quantized base and re-quantizing can shift outputs.

| Setup | Rough training memory | Fits on |
| --- | --- | --- |
| 1–2B, QLoRA | ~4–6 GB | Free T4 (16 GB) |
| 7–8B, QLoRA | ~10–16 GB | T4 (tight) / L4 / A10 |
| 7–8B, LoRA bf16 | ~20–28 GB | A100-40G / L40S |
| 7–8B, full FT | ~130 GB+ | Multi-GPU FSDP |

(Depends heavily on sequence length, batch size and gradient checkpointing.)

---

## 5. SFT internals

### 5.1 Chat templates: the #1 silent bug

The model never sees "messages". It sees one token stream with role markers, which differ per model family:

```
<|im_start|>system\nYou are...<|im_end|>\n<|im_start|>user\nLaptop won't...<|im_end|>\n<|im_start|>assistant\n{"category":...}<|im_end|>
```

- Fine-tune an instruct model with **its own template** (`tokenizer.apply_chat_template`). A mismatched template (wrong markers, missing EOS) still trains to a low loss but produces a model that rambles past the answer, never stops, or degrades. That's because inference uses a different format than training did.
- The **EOS / end-of-turn token must be in the labels**, or the model never learns to stop.
- Tool calls have template-specific formats too. Use the model's official tool-calling template.

### 5.2 Loss masking

Labels are the input ids shifted by one, with **−100 (ignored) on every system/user/tool token**. The loss is computed only on assistant tokens.
- Why: you want p(response | prompt), not a model that learns to generate user prompts. Training on prompts wastes capacity, and with long prompts it dominates the loss.
- Multi-turn: mask all non-assistant turns, and train on every assistant turn (or only the last, if earlier ones are low quality).
- Bug signature: the loss looks great, but the model starts writing "User:" turns itself → masking is wrong.

### 5.3 Packing

Short examples padded to max length waste compute on pad tokens. **Packing** concatenates several examples into one sequence. The catch: with a plain causal mask, example 2 can attend to example 1, which causes cross-contamination. Correct packing uses **document-aware masking** (block-diagonal attention / FlashAttention varlen with per-example position ids) so each example attends only to itself. Naive packing (without the mask) is common and mostly works for pretraining, but hurts SFT on tasks where examples are unrelated. Check that your trainer's packing mode is boundary-aware **[verify TRL option]**.

### 5.4 Sequence length, batch and learning rate

- Truncation silently cuts responses (the model learns to stop mid-answer) or drops the instructions. Measure the length distribution and set max length to cover ~99% of examples.
- The loss is averaged per token, so batches with long responses dominate the gradient. Some trainers normalize per sequence. Know which yours does.
- LoRA lr is typically 1e-4 to 3e-4 (adapters start at zero and need a large step). Full FT lr is ~1e-5 to 2e-5. Too high → forgetting and repetitive outputs. Too low → the model barely changes from base.
- 1–3 epochs. More epochs on small data means memorization: train loss → 0 with outputs copied from the training set.

### 5.5 Data quality > quantity

- **LIMA** (Zhou et al., 2023): ~1,000 carefully curated examples produced a strong chat model, which supports the "superficial alignment hypothesis": pretraining provides the knowledge, and SFT mostly teaches format and style. Caveat: this holds for style/format alignment, and harder skills still need more data.
- What "quality" means operationally: correct, consistent in format and policy (contradictory examples teach the model to be random), diverse in inputs (otherwise it overfits surface patterns), with deduped prompts, and with no eval leakage (split by source, not by row).
- **Synthetic data:** generate with a strong model, **filter with your evals/verifiers**, then train. Unfiltered synthetic data teaches the teacher's mistakes.

---

## 6. Evaluating a fine-tune (and diagnosing it)

Compare on the same held-out set: **base + best prompt**, **fine-tuned**, and **big model** (the ceiling), on task metrics plus latency and $/1k requests.

Also check:
- **General capability regression:** a small general benchmark plus a set of unrelated prompts you care about (forgetting, §7).
- **Format adherence** and stopping behavior.
- **Safety behavior:** fine-tuning on even benign data can erode safety training (Qi et al., 2023 **[verify]**). Re-run refusal and safety prompts.
- **Calibration and hallucination** on questions the training set didn't cover.

| Symptom | Likely cause |
| --- | --- |
| Train loss ↓, eval flat | Train/eval mismatch, template mismatch at inference, data doesn't cover the eval distribution |
| Train loss → ~0, eval ↓ | Overfitting/memorization: fewer epochs, lower rank, more diverse data |
| Never stops / rambles | EOS missing from labels; template mismatch |
| Generates user turns | Loss masking wrong |
| Repetitive, degenerate text | lr too high; over-training; packing contamination |
| Barely different from base | lr too low; adapters not attached where you think (check the trainable param count); wrong modules targeted |
| Good offline, bad in prod | Served with a different template, sampling params or quantization than evaluated |

---

## 7. Catastrophic forgetting

**Mechanism:** gradients from the new task move weights that encoded other capabilities. Nothing in the loss protects them. Narrow data plus many steps plus a high lr causes the most drift.

**Mitigations, roughly by cost:**
1. **PEFT/LoRA** (constrains the update to low rank; "forgets less", §3.3).
2. Lower lr, fewer steps, early stopping on a general eval.
3. **Replay/mixing:** blend 5–20% general instruction data into the fine-tuning set.
4. A **KL penalty to the base model** (built into RLHF/DPO via the reference model, §8–9).
5. **Model merging** (§12) to recover general ability.
6. Regularizers like EWC (penalize changing weights important to old tasks). Mostly academic for LLMs.

---

## 8. RLHF internals

**Why preferences at all:** many qualities (helpful, concise, safe, good tone) are easy to judge in comparison and hard to demonstrate perfectly. SFT can only imitate. Preference learning optimizes "better than".

### 8.1 Reward model (Bradley–Terry)

Collect pairs (prompt x, chosen y_w, rejected y_l). Model P(y_w ≻ y_l) = σ(r(x,y_w) − r(x,y_l)), where r is a scalar head on an LLM. Train it by maximizing the log-likelihood of the observed preferences. Only reward *differences* matter, so the scale is arbitrary.

### 8.2 PPO stage

Optimize the policy π to maximize `E[r(x,y)] − β·KL(π ‖ π_ref)`:
- π_ref = the SFT model (frozen). The **KL penalty** keeps the policy from drifting into regions where the reward model is wrong. Without it, the policy finds adversarial outputs that score high and read terribly (reward hacking).
- PPO needs a **value model** (critic) to estimate expected reward per token for advantage estimation (GAE), plus the clipped objective to keep updates small.
- **In memory at once:** the policy, the reference, the reward model and the value model, which is four LLMs. Generation (rollouts) is in the training loop, and that's slow. Many hyperparameters, and it's notoriously unstable. This cost is exactly why DPO and GRPO took off.

### 8.3 Reward hacking (classic examples)

The policy exploits reward-model blind spots: longer answers (RMs often prefer length), confident tone, flattery and agreement (sycophancy), excessive hedging or refusals if safety is over-rewarded, and formatting tricks (bullet lists everywhere). These show up as rising reward-model scores while human/eval quality stalls or drops. **Always track an independent eval, not just the reward.**

---

## 9. DPO and its family

### 9.1 The derivation intuition

The KL-constrained RLHF objective has a closed-form optimal policy:

```
π*(y|x) ∝ π_ref(y|x) · exp(r(x,y)/β)
⇒ r(x,y) = β·log(π*(y|x)/π_ref(y|x)) + β·log Z(x)
```

So any policy defines an **implicit reward**: β times its log-ratio to the reference. Substitute that into the Bradley–Terry loss, and the intractable Z(x) cancels in the *difference* between chosen and rejected:

```
L_DPO = −log σ( β·[ log π_θ(y_w|x)/π_ref(y_w|x) − log π_θ(y_l|x)/π_ref(y_l|x) ] )
```

The result: preference optimization as a **classification-style loss over pairs**, with no reward model, no sampling during training and no value network. You need only two models (the policy, and the frozen reference, whose log-probs can be precomputed).

**β:** large β means a stronger implicit KL, so the model stays close to the reference with smaller changes. Small β allows more aggressive moves and more risk of degeneration. Typical values are 0.1–0.5.

### 9.2 DPO failure modes

- **Likelihood displacement:** the loss only cares about the *margin*. It can be minimized by pushing **both** chosen and rejected log-probs down, with rejected falling faster. The chosen response becomes less likely in absolute terms, and probability mass moves to unseen (sometimes worse) outputs. Watch the chosen log-prob during training, not just the margin or accuracy.
- **Length exploitation:** the log-prob of a sequence sums over tokens, so length interacts with the margin. Combined with length-biased preference data (chosen answers tend to be longer), DPO models get verbose. Mitigations: length-controlled data, length normalization (SimPO), and eval with length-controlled win rates.
- **Off-policy data:** pairs generated by *another* model are off-policy, so the policy learns from outputs it would never produce. Effectiveness drops. **Iterative/online DPO** (sample from the current policy, label with a judge or RM, retrain) works noticeably better.
- **Overfitting:** after 1–3 epochs the margin keeps growing while quality falls. Early-stop on an eval.
- **Noisy preferences** (ties, inconsistent labelers) are amplified. Filter low-agreement pairs.

### 9.3 The variants: what each changes and why

| Method | Change | Trade-off |
| --- | --- | --- |
| **IPO** | Squared loss on the margin, to a target | Fixes DPO's tendency to overfit deterministic preferences |
| **KTO** | Uses unpaired binary feedback (good/bad) with a prospect-theory-inspired loss | Works with thumbs up/down logs, the most common production signal; no pairs needed |
| **ORPO** | Adds an odds-ratio preference term to the SFT loss; no reference model | One stage instead of SFT → DPO; less memory; less control |
| **SimPO** | Uses the *length-normalized* average log-prob as the implicit reward, plus a target margin; no reference model | Counters length exploitation; cheaper; can drift more without the reference anchor |

**Production data source:** your own traces. Thumbs up/down (KTO); user edits (edited = chosen, original = rejected); judge-ranked pairs sampled from the current model (online DPO). That's the data flywheel from doc 06 feeding training.

---

## 10. RL with verifiable rewards (RLVR) and GRPO

### 10.1 Why verifiable rewards changed things

When correctness can be **checked by a program** (the math answer equals the reference, unit tests pass, the output parses against a schema, SQL returns the expected rows), you don't need human preferences or a learned reward model. A learned RM is exploitable. A good verifier is (mostly) not. RL directly against outcomes produced reasoning models: they learn, without being shown how, to write longer chains of thought, check intermediate steps and backtrack (DeepSeek-R1, 2025).

### 10.2 GRPO mechanics

For each prompt x:

1. Sample a **group** of G responses (e.g. 8–64) from the current policy.
2. Score each with the verifier → rewards r₁…r_G.
3. **Group-relative advantage:** `Â_i = (r_i − mean(r)) / std(r)`, applied to every token of response i.
4. Update with a PPO-style clipped objective using those advantages, plus a KL term to the reference policy.

**Why no critic:** PPO's value network estimates the "expected reward baseline". GRPO uses the *group mean* as the baseline instead: an empirical, per-prompt baseline that costs extra samples but removes an entire LLM-sized model and its training instability. That makes it cheaper in memory and simpler.

**Consequences:**
- If all G samples get the same reward (all right or all wrong), std = 0 and the advantage is 0: **no learning signal from that prompt.** Curriculum matters. You want prompts the model solves *sometimes*. Filter out ones that are always solved or never solved.
- Rollout generation dominates compute, so RL training stacks embed a fast inference engine (vLLM) for sampling.
- Long outputs: per-sequence vs per-token loss normalization affects length bias. Several follow-up variants (e.g. DAPO, Dr. GRPO) adjust normalization, clipping and KL for stability and to avoid length blowup **[verify specifics]**.

### 10.3 Reward hacking in RLVR

The verifier is now the attack surface:
- Code tasks: special-casing visible tests, editing or deleting tests, `sys.exit(0)` before failures, hardcoding expected outputs.
- Math: exploiting answer-parsing loopholes (multiple answers, formatting tricks).
- Format rewards: satisfying the format with empty content.

Mitigations: hidden tests, sandboxed execution with integrity checks, multiple independent verifiers, penalties for suspicious patterns, and regularly **reading samples**. A rising reward with no improvement on a held-out eval means hacking.

### 10.4 When you'd use it

A small model (0.5–3B) plus a verifiable task you care about: "output JSON valid against schema X with correct fields", "SQL whose result matches", "triage category matches the label". A TRL `GRPOTrainer` run on a free or cheap GPU is a weekend project with strong interview value **[verify API]**.

---

## 11. Serving fine-tuned models

- **Merged weights:** simplest, with zero overhead, but one deployment per fine-tune.
- **Multi-LoRA serving:** one base model in GPU memory with many small adapters (tens of MB each). vLLM/SGLang batch requests for *different* adapters together, using specialized kernels (Punica/S-LoRA style) that apply each request's adapter within one batched forward pass. That's per-customer fine-tunes at near single-model cost, and it's a strong multi-tenant architecture point. Limits: max adapters resident on the GPU, max rank, and some throughput overhead versus a merged model.
- **Quantized serving of a fine-tune:** evaluate *after* quantization. Merge first, then quantize (GPTQ/AWQ calibration on in-domain data helps).
- **Managed:** Vertex AI supervised tuning for Gemini (you get a tuned endpoint), Model Garden for open models; Bedrock custom models; OpenAI fine-tuning (SFT/DPO/RFT) **[verify current offerings]**.

---

## 12. Distillation and model merging

### 12.1 Distillation variants

| Variant | Signal | Trade-off |
| --- | --- | --- |
| **Sequence-level** (SFT on teacher outputs) | Teacher's sampled text | Works through any API; loses the teacher's uncertainty information. The cheapest and most common |
| **Logit / KL distillation** | Teacher's full token distribution (soft targets), minimizing KL(teacher ‖ student) per token | Much richer signal per token ("dark knowledge": relative probabilities of wrong answers). Needs teacher logits (open weights) and the **same tokenizer**, or alignment tricks |
| **On-policy distillation** | Student generates, teacher scores/provides logits on the student's own outputs | Fixes exposure bias (the student learns to recover from its own mistakes); costs teacher inference in the loop |

Forward KL (teacher‖student) makes the student cover all teacher modes (mass-covering, can be blurry). Reverse KL makes it pick modes (mode-seeking, sharper, can drop diversity). The choice shows up in output diversity.

Check the model provider's terms before training on its outputs.

### 12.2 Model merging (briefly)

Combine fine-tunes of the *same base* in weight space, with no extra training:
- **Linear/weight averaging** ("model soups"): average the weights of fine-tunes that share an init.
- **Task arithmetic:** task vector = fine-tuned − base. Add vectors to combine skills, subtract to remove behaviors.
- **TIES / DARE:** prune small deltas and resolve sign conflicts before merging, to reduce interference.

Uses: recover general ability after a narrow fine-tune (merge with the base or instruct model), combine skills from separate LoRAs. Tool: `mergekit` **[verify]**. Results are empirical. Always evaluate.

---

## 13. Hyperparameter cheat sheet (starting points, not truths)

| Setting | SFT LoRA | DPO (LoRA) | GRPO |
| --- | --- | --- | --- |
| lr | 1e-4 – 3e-4 | 5e-7 – 5e-6 (much lower!) | ~1e-6 (full) / ~1e-5 (LoRA) **[verify]** |
| Epochs | 1–3 | 1–2 | n/a (steps) |
| Key extra | r, α, target modules | β 0.1–0.5 | group size G, KL coef, max completion length |
| Watch | train vs eval loss, eval task score | chosen log-prob (displacement), margin, length | reward, eval score, response length, zero-std fraction |

DPO lrs are orders of magnitude lower than SFT lrs because DPO pushes log-ratios directly and diverges easily.

---

## 14. Tools

Hugging Face **TRL** (SFTTrainer, DPOTrainer, KTOTrainer, GRPOTrainer), **PEFT** (LoRA/DoRA configs), **bitsandbytes** (4/8-bit), **Unsloth** (fast, memory-lean single-GPU), **Axolotl** (YAML-driven training), **torchtune**, **OpenRLHF**/**verl** (large-scale RL), **mergekit** **[verify current state of each]**.

```python
# SFT with LoRA via TRL   [verify current args]
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
trainer = SFTTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    train_dataset=ds["train"], eval_dataset=ds["test"],
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    args=SFTConfig(output_dir="out", num_train_epochs=2, learning_rate=2e-4, per_device_train_batch_size=4,
                   gradient_accumulation_steps=4, bf16=True, eval_strategy="steps", eval_steps=50,
                   assistant_only_loss=True),   # loss masking  [verify flag name]
)
trainer.train()
```

Before training, always print: the trainable parameter count (`model.print_trainable_parameters()`), one fully rendered training example (template + labels with −100 shown), and the token-length distribution.

---

## You must be able to explain

1. Why fine-tuning is the wrong tool for facts (the mechanism, not just the slogan).
2. LoRA's math: why B=0 at init, what α/r does, why rsLoRA exists, which modules to target, and why LoRA doesn't save activation memory.
3. "LoRA learns less and forgets less": when LoRA is enough and when it isn't.
4. NF4, block-wise quantization, double quant, paged optimizers; why QLoRA is slower than LoRA.
5. Chat templates, loss masking, EOS, and boundary-aware packing: the bug each one causes when wrong.
6. RLHF's four models and why PPO needs a value model; three reward-hacking patterns.
7. How DPO turns RLHF into a pairwise loss (the implicit reward, Z cancels), what β does, and likelihood displacement.
8. GRPO's group-relative advantage, why there's no critic, and why all-correct groups teach nothing.
9. Sequence-level vs logit distillation; forward vs reverse KL.
10. How you'd prove a fine-tune was worth shipping, and how you'd serve 100 customer fine-tunes.

## Build task (1–2 days, free/cheap GPU)

1. **SFT:** generate ~1,000 labeled triage examples with a big model, filter them with your Tracebase evals, and QLoRA-fine-tune a ~1B model. Print the rendered template and masked labels before training.
2. **Compare:** (a) small model + few-shot, (b) fine-tuned small model, (c) big model, on accuracy, format validity, latency and $/1k requests. Add a 30-prompt general-capability check for forgetting.
3. **Ablate:** r = 8 vs 64 (with rsLoRA), attention-only vs all-linear targets. One table.
4. **Optional DPO:** sample 2 responses per prompt from your fine-tune, have a judge pick the winner, and run DPO. Plot chosen log-prob and response length over training to see displacement and length drift for yourself.
5. **Optional GRPO:** reward = schema-valid AND correct category. Track reward, eval accuracy, and response length.
