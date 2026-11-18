# 11 · Inference and Serving

Serving LLMs is a systems problem: memory hierarchy, scheduling, caching, batching, parallelism and autoscaling under a latency SLO. This is where your infra background turns into an AI advantage. Every technique below exists because of one physical fact: **moving bytes is slower than doing math on them.**

Products, versions, flags and hardware numbers are marked **[verify]**. The mechanisms are stable; the numbers move every year.

---

## 1. The GPU, as a serving engineer needs to see it

### 1.1 Memory hierarchy

```
            capacity        bandwidth (order of magnitude)
Registers   ~256 KB / SM    fastest
SRAM        ~192–228 KB/SM  ~10–20+ TB/s aggregate   (shared memory / L1, programmer-managed)
L2 cache    ~40–50 MB       several TB/s
HBM         40–80+ GB       ~2–3.35 TB/s (A100 / H100 SXM) ; ~300 GB/s (L4, GDDR6)   [verify]
Host RAM    100s of GB      PCIe ~32–64 GB/s
NVMe / GCS  TBs             1–10 GB/s
```

- An **SM (streaming multiprocessor)** is the unit of parallel execution: an A100 has 108 SMs and an H100 SXM 132 **[verify]**. Each SM has **tensor cores** (matrix-multiply units, where almost all of the FLOPs come from) and a small, very fast SRAM.
- A **kernel** is a function launched on the GPU across thousands of threads. Each kernel launch costs CPU-side overhead of a few microseconds. That matters for decode, where one step can be hundreds of small kernels (see CUDA graphs, §8.3).
- The key mismatch: the weights live in HBM, but the math happens in SRAM and registers. **Every byte of weight must be streamed HBM → SRAM for every forward pass.**

### 1.2 Roofline model and arithmetic intensity

**Arithmetic intensity (AI)** = FLOPs performed ÷ bytes moved from HBM.

A kernel is:
- **memory-bound** if AI < peak FLOPs ÷ peak bandwidth (the "ridge point"),
- **compute-bound** if AI > ridge point.

Ridge points (dense BF16, approximate) **[verify]**:

| GPU | Peak BF16 dense | HBM BW | Ridge (FLOPs/byte) |
| --- | --- | --- | --- |
| A100 80GB | ~312 TFLOPS | ~2.0 TB/s | ~156 |
| H100 SXM | ~989 TFLOPS | ~3.35 TB/s | ~295 |
| L4 | ~121 TFLOPS | ~0.3 TB/s | ~400 |

**Apply it to a linear layer** `Y = X·W`, with W of shape `d×d` in BF16 (2 bytes per weight) and X holding `B` token vectors:

- FLOPs ≈ `2·B·d²`. Bytes ≈ `2·d²` (weights dominate).
- **AI ≈ B FLOPs/byte**, where B is the number of tokens processed together.

So:
- **Decode at batch 1:** B = 1 → AI ≈ 1, i.e. 150–400× below the ridge. The tensor cores sit idle >99% of the time waiting for weights. **Memory-bound.**
- **Prefill of a 2,000-token prompt:** B = 2000 → far above the ridge. **Compute-bound.**
- **Decode at batch 64:** AI ≈ 64. Still memory-bound on an A100, but 64× more useful work per byte read. This is why batching is the core serving lever.

**Attention breaks this nice picture.** Weights are shared across requests, so batching amortizes them. The **KV cache is per request**: during decode, each sequence reads its own K/V and does ~2 FLOPs per element. So attention's AI stays ≈ 1 no matter how many requests you batch. **GQA** raises it: one K/V head serves `g` query heads, so AI ≈ g. That's a hidden reason GQA matters for serving throughput, not just memory.

**Consequence you'll observe:** at high concurrency with long contexts, time per decode step is dominated by KV-cache reads, not weight reads. Throughput then scales with KV-cache size and bandwidth rather than with batch size, which is why KV compression (§6) matters as much as weight quantization.

### 1.3 The decode back-of-envelope (from v1, still correct)

```
tokens/sec (batch 1) ≈ memory_bandwidth / bytes_of_weights
8B model, bf16 (16 GB) on A100 (~2 TB/s):  ≈ 125 tok/s ceiling (real: ~60–70% of it)
same model int4 (~4.5 GB):                 ≈ 3.5× faster
on L4 (~300 GB/s), bf16:                    ≈ 19 tok/s
```

Real systems fall short of the ceiling because of kernel launch gaps, attention/KV reads, sampling, and Python overhead between steps.

---

## 2. Prefill vs decode: two different workloads in one server

| | Prefill | Decode |
| --- | --- | --- |
| Tokens per sequence per step | All prompt tokens | 1 |
| Bound by | Compute (tensor cores) | Memory bandwidth (weights + KV) |
| Attention cost | O(n²) over the prompt; FlashAttention makes it IO-efficient | O(n) per token: reads the whole KV cache |
| What users feel | **TTFT** | **TPOT / ITL** (inter-token latency) |
| Batching benefit | Small (already saturated) | Huge |

**The fundamental scheduling conflict:** if you put a 10k-token prefill into the same step as 50 decoding sequences, that step takes as long as the prefill. All 50 users see a stall: an ITL spike, a form of **head-of-line blocking**. If you instead delay the prefill, the new user's TTFT grows. Every scheduler design in §4 and §7 is a different answer to this conflict.

---

## 3. FlashAttention: the mechanism

**The problem.** Naive attention for a sequence of N tokens computes `S = QKᵀ` (N×N), writes S to HBM, reads it back for softmax, writes P, and reads P again to compute `PV`. For N = 8k that's 64M elements per head per layer moving through HBM several times. The math is cheap; **the HBM traffic is the cost**.

**The idea.** Never materialize S or P in HBM. Tile Q, K and V into blocks that fit in SRAM, and compute the output block by block.

**The obstacle.** Softmax needs the max and the sum over a whole row, but you only see one block of keys at a time.

**Online softmax (the trick).** Process the K/V blocks for a query row one at a time, keeping running statistics:

```
m  = running max of scores seen so far
l  = running sum of exp(score - m)
O  = running (unnormalized) output

for each K/V block j:
    s_j   = q · K_jᵀ                      # scores for this block (in SRAM)
    m_new = max(m, max(s_j))
    scale = exp(m - m_new)                # rescale old accumulators to the new max
    p_j   = exp(s_j - m_new)
    l     = l*scale + sum(p_j)
    O     = O*scale + p_j · V_j
    m     = m_new
output = O / l
```

This is mathematically exact, not an approximation. The rescaling by `exp(m − m_new)` corrects earlier partial sums whenever a larger max appears.

**Backward pass (training):** instead of storing P (N×N), store only `m` and `l` per row (the log-sum-exp) and **recompute** the attention blocks during the backward pass. Recomputation costs extra FLOPs but saves HBM traffic, and since we're memory-bound, it's a net win.

**IO complexity:** standard attention needs Θ(N·d + N²) HBM accesses. FlashAttention needs Θ(N²·d²/M), where M is the SRAM size. That's several times less for typical d and M (Dao et al., 2022).

**Versions:**
- **FA2:** better work partitioning (parallelize over the sequence length too, fewer non-matmul FLOPs).
- **FA3:** Hopper-specific (asynchronous TMA loads, warp specialization, FP8) **[verify]**.
- **Flash-Decoding:** in decode there's one query token, so parallelizing over queries gives too little work to fill the GPU at small batch. It splits the *KV sequence* across thread blocks (split-K), computes partial softmax stats in parallel, then reduces them with the same online-softmax math.

**Trade-off:** FlashAttention changes the summation order, so results differ in the last bits from naive attention. That's one more source of the non-determinism from [AI-02 §5].

---

## 4. Continuous batching (Orca) and why static batching fails

**Static batching:** collect B requests, run them together until *all* finish. Two failures:
1. Short requests wait for the longest one (output lengths vary 10–1000×). The GPU computes padding for finished sequences.
2. New requests wait for the whole batch to finish: queueing latency.

**Orca (Yu et al., OSDI 2022): iteration-level scheduling.** The scheduler decides the batch **every decode step**. Finished sequences leave immediately, and waiting requests join at the next step.

**The obstacle Orca solved:** requests in one step have different lengths, and some are in prefill while others are decoding, so you can't stack them into one rectangular tensor. **Selective batching:** flatten all tokens from all requests into one long token dimension for the non-attention ops (the linear layers don't care which request a token belongs to). Run attention per request, or with a kernel that understands variable-length sequences.

**Result:** throughput gains of large multiples over static batching at the same latency. This pattern is now universal.

---

## 5. vLLM internals

### 5.1 The problem PagedAttention solves

Before vLLM, servers allocated each request's KV cache as one **contiguous** buffer sized for the *maximum* possible length. That causes:
- **Reservation waste:** you allocate for 2,048 tokens and the request uses 300.
- **Internal fragmentation:** the unused tail of each buffer.
- **External fragmentation:** gaps between buffers that are too small to use.

The vLLM paper (Kwon et al., SOSP 2023) measured only ~20–40% of KV memory holding real tokens in prior systems, versus near-zero waste (<4%) with paging. Since KV memory caps the batch size, that means **2–4× more throughput** at the same latency.

### 5.2 PagedAttention: virtual memory for the KV cache

- GPU KV memory is pre-allocated as a pool of fixed-size **blocks** (pages), each holding the K/V for e.g. 16 tokens across all layers/heads **[verify default block size]**.
- Each sequence has a **block table** mapping logical block i → physical block id, just like a page table.
- Blocks are allocated **on demand** as the sequence grows. Waste is at most one partially filled block per sequence.
- The attention kernel takes the block table and gathers K/V from non-contiguous blocks. That's the "Paged" in PagedAttention: an indirection inside the kernel.

### 5.3 Sharing: copy-on-write

Parallel sampling (n samples from one prompt) and beam search share the prompt's KV:
- Blocks carry a **reference count**. All n sequences' block tables point to the same physical prompt blocks.
- When a sequence writes into a shared block (the last, partially filled one), the block manager **copies on write**: allocate a new block, copy, decrement the refcount. This is the same mechanism as `fork()` in an OS.

### 5.4 The scheduler loop (conceptual)

Each engine step:

```
1. Admit / continue sequences under budgets:
     - max_num_seqs           (max concurrent sequences)
     - max_num_batched_tokens (token budget per step: decode tokens + prefill chunk tokens)
     - free KV blocks
2. Decode-first policy: running sequences get their 1 token each; remaining token budget goes
   to prefill chunks of waiting requests (chunked prefill, §5.6).
3. If KV blocks run out: PREEMPT (§5.5).
4. Build the flattened batch + block tables → one forward pass → sample → append tokens.
5. Free blocks of finished sequences; stream tokens to clients.
```

vLLM's **V1 engine** (2025) unified the prefill/decode distinction into a token budget per step, made chunked prefill and prefix caching on by default, and moved the API server/tokenization into separate processes so Python overhead doesn't stall the GPU loop **[verify current defaults]**.

### 5.5 Preemption: what happens when memory runs out

Requests grow unpredictably, so the pool can run dry mid-generation. The scheduler evicts sequences (typically the most recently admitted, preserving FCFS fairness) and later restores them by either:
- **Recompute:** drop their KV and re-run prefill over prompt + generated tokens when re-admitted. Costs compute, needs no host memory. Usually preferred because prefill is fast.
- **Swap:** copy the blocks to CPU RAM over PCIe and back later. Costs PCIe bandwidth and host memory.

**Failure mode: preemption thrash.** With too many concurrent long-context requests, sequences are repeatedly preempted and recomputed. GPU utilization looks high but goodput collapses and latency explodes. The engine logs preemption warnings and exposes a counter metric **[verify metric name]**. Fixes:
- lower `max_num_seqs`,
- lower `max_model_len`,
- more GPU memory for KV (higher `gpu_memory_utilization`, a quantized KV cache),
- admission control at the gateway.

### 5.6 Chunked prefill

Split a long prefill into chunks (e.g. 512–2,048 tokens) and pack each chunk into a step **alongside** the ongoing decodes, subject to the per-step token budget.

- **Win:** decodes never stall for a whole long prefill, so ITL stays smooth, and steps mix compute-heavy (prefill) and memory-heavy (decode) work, improving utilization.
- **Cost:** a long prompt's TTFT grows slightly (it's spread over several steps), and attention over a chunk must read the KV of all earlier chunks.
- **Knob:** `max_num_batched_tokens`. Smaller favors ITL; larger favors TTFT and throughput.

### 5.7 Automatic prefix caching

- Each *full* block is identified by a hash: `hash(parent_block_hash, token_ids_in_block, extras)`, where extras include the LoRA id and multimodal inputs. It's a **hash chain**, so a block's identity depends on the entire prefix before it. That's necessary because K/V values depend on all previous tokens.
- When a new request arrives, hash its prompt blocks in order and reuse any blocks already in the cache. Prefill then starts at the first miss.
- Blocks with refcount 0 stay cached and are evicted LRU only when memory is needed.
- **Implications for prompt design (you saw this in [AI-03 §7]):** a single changed token early in the prompt (a timestamp in the system prompt!) changes every downstream hash, giving zero reuse. Put stable content first. Tracebase can measure this in Phase 6 as the cache-hit ratio.
- **Security note:** shared prefix caches across tenants can leak timing information (a cache hit is faster). Multi-tenant servers can salt the hash per tenant **[verify vLLM option]**.

### 5.8 SGLang's RadixAttention (the alternative design)

SGLang keeps the KV cache in a **radix tree** keyed by token sequences:
- Any shared prefix of any length is matched (not just whole blocks), including branching conversations and few-shot templates.
- Eviction is LRU over **leaf** nodes, so shared trunks stay resident.
- **Cache-aware scheduling:** among waiting requests, prefer those with the longest cached prefix, which increases hit rate (with fairness safeguards).

It's strongest for agentic/multi-call workloads where many calls share long prefixes (system prompt + tools + history). That's exactly Tracebase's traffic shape. SGLang also pioneered a compressed-FSM approach to fast structured output (§9).

---

## 6. KV-cache size and compression

```
KV bytes/token = 2 (K,V) × n_layers × n_kv_heads × head_dim × bytes_per_value
Llama-3-8B-like: 2 × 32 × 8 × 128 × 2 = 128 KiB/token → 8k context = 1 GiB per sequence
```

| Technique | Mechanism | Trade-off |
| --- | --- | --- |
| **MQA** (Shazeer 2019) | All query heads share 1 K/V head | Max saving; some quality loss |
| **GQA** (Ainslie et al. 2023) | Groups of query heads share K/V heads (e.g. 32 Q / 8 KV) | Near-MHA quality, 4–8× smaller cache; raises attention AI (§1.2) |
| **MLA** (DeepSeek-V2) | Cache a low-rank **latent** vector per token instead of full K/V; up-projection matrices are absorbed into the query/output projections at inference | Much smaller cache than GQA at comparable quality; more complex kernels |
| **Sliding-window attention** | Attend only to the last W tokens in some or all layers | Bounded cache; loses long-range recall unless mixed with global layers |
| **FP8 / INT8 KV cache** | Store K/V in 8 bits with per-head/per-block scales | ~2× capacity; small accuracy risk, especially on long-context retrieval tasks. Evaluate |
| Eviction / compression (H2O, StreamingLLM "attention sinks") | Drop low-importance tokens; keep the first tokens as attention sinks | Research-grade; risky for exact-recall tasks like RAG |

**Rule:** a model's KV design (GQA ratio, MLA, windows) is a **serving-cost property** as much as an accuracy property. When comparing open models for self-hosting, compute KV bytes/token before anything else.

---

## 7. Speculative decoding: why it's exact

**Problem:** decode is memory-bound, so the GPU has idle compute. The target model can verify k tokens in one forward pass for almost the same cost as generating one (it's like a tiny prefill).

**Mechanism (Leviathan et al. 2023; Chen et al. 2023):**

```
1. Draft: a cheap proposer generates γ tokens x1..xγ with probabilities q(xi).
2. Verify: one target forward pass over prompt+draft gives p(xi) for every position (+1 extra).
3. For i = 1..γ: accept xi with probability min(1, p(xi)/q(xi)).
   On the first rejection at position i: sample a replacement from the residual
   distribution  norm(max(0, p − q))  and stop.
4. If all γ accepted: sample one bonus token from p at position γ+1.
```

**Why the output distribution is exactly p (not an approximation):** this is rejection sampling. Tokens the draft over-proposes (q > p) are accepted only in proportion p/q. Tokens the draft under-proposes are recovered through the residual distribution. Summed together, every token's probability is exactly p(x). With greedy decoding, it reduces to "accept while the draft token equals the target's argmax."

**Expected speedup:** with per-token acceptance rate α and draft length γ, the expected tokens per target pass is `(1 − α^{γ+1}) / (1 − α)`. With α = 0.8 and γ = 4, that's ≈ 3.4 tokens per pass, minus the draft's cost.

**Draft choices:**

| Proposer | Mechanism | Notes |
| --- | --- | --- |
| Small draft model | Same tokenizer/family, 10–50× smaller | Needs extra memory; acceptance depends on family alignment |
| **Medusa** | Extra decoding heads on the target predict tokens +2, +3…; candidates verified as a tree with tree attention | No separate model; heads need training |
| **EAGLE** (1/2/3) | A light autoregressive head drafts at the **feature** level (the target's hidden states), not tokens | High acceptance; widely supported in vLLM/SGLang **[verify]** |
| **N-gram / prompt lookup** | Copy continuations of n-grams found in the prompt | Free; excellent for RAG answers quoting sources, code editing, summarization |

**When it hurts:**
- **At high batch sizes** the GPU is already closer to compute-bound, so verifying rejected tokens wastes real compute. Speedups shrink or go negative. Speculation is a *low-concurrency latency* optimization.
- With **high-temperature sampling** acceptance drops.
- **Mismatched domains** (draft trained on chat, target serving code) lower α.

Measure α in production. It's the whole story.

---

## 8. Quantization internals

### 8.1 Basic mechanics

- **Symmetric (absmax):** `scale = max|w| / 127`, `q = round(w / scale)`, dequant `w ≈ q · scale`.
- **Asymmetric (zero-point):** `scale = (max − min) / 255`, `zp = round(−min / scale)`. Better for skewed distributions (e.g. post-ReLU activations).
- **Granularity:** per-tensor (one scale, so outliers ruin precision for everything) → per-channel (one scale per output row) → **per-group** (one scale per g = 64/128 weights, the standard for INT4). Finer granularity means better accuracy, with more scale storage and slightly slower kernels.
- **What gets quantized:**
  - **Weight-only (W4A16, W8A16):** weights are stored low-bit and dequantized to BF16 in registers before the matmul. Cuts HBM bytes, so it **speeds up memory-bound decode**, but doesn't speed up compute-bound prefill.
  - **Weights + activations (W8A8 INT8/FP8):** the matmul itself runs in low precision on tensor cores. This **speeds up compute-bound prefill and high-batch decode**.
  - **KV cache** (§6).

### 8.2 Why naive INT8 broke LLMs: outliers

**LLM.int8()** (Dettmers et al. 2022) found that past ~6.7B parameters, a few **activation feature dimensions** carry systematically huge magnitudes (outliers up to ~20× typical). With per-tensor activation quantization, the outliers set the scale, so every normal value rounds to 0 or 1 and quality collapses.

Their fix was **mixed-precision decomposition:** matmul the outlier columns in FP16 and everything else in INT8. Accurate, but the split slows kernels.

### 8.3 SmoothQuant: move the difficulty

Activations are hard to quantize (outliers); weights are easy (smooth). Since `Y = X·W = (X·diag(s)⁻¹)·(diag(s)·W)`, you can divide each activation channel by `s_j` and multiply the matching weight row by `s_j`, with no change to Y.

Choose `s_j = max|X_j|^α / max|W_j|^{1−α}` (α ≈ 0.5) to balance the difficulty between the two. The scales are folded into the preceding LayerNorm/linear offline, so the cost at runtime is zero. This enables fast **W8A8**.

### 8.4 GPTQ: second-order error compensation

GPTQ quantizes one layer at a time, using a few hundred calibration samples:
- It quantizes weights **one column at a time**.
- After quantizing a column, it **updates the not-yet-quantized columns** to compensate for the error introduced. The update uses the inverse Hessian of the layer's reconstruction loss, `H = 2XXᵀ`, computed from the calibration activations. This is the Optimal Brain Surgeon idea, made efficient with Cholesky decompositions and lazy batched updates.
- The result is INT4/INT3 weights with small accuracy loss, and very large models quantized in GPU-hours.
- **Risk:** calibration data mismatch. Calibrate on English web text and serve Hindi or code, and the errors land where you didn't calibrate.

### 8.5 AWQ: protect the salient weights

AWQ's observation: ~1% of weight channels matter most, namely those that multiply **large activations**. Keeping them in FP16 works but needs mixed kernels.

Instead, AWQ **scales up** the salient channels before quantization (and scales the activations down to compensate, as in SmoothQuant). Scaling a weight up reduces its *relative* rounding error. The per-channel scale `s = s_X^α` is found by a small grid search per layer. There's no backprop and no Hessian, so it's fast and robust to calibration-set choice.

**Popular for INT4 serving** with fast kernels (e.g. Marlin) **[verify]**.

### 8.6 FP8 formats

| Format | Exponent/mantissa bits | Max | Use |
| --- | --- | --- | --- |
| **E4M3** | 4 / 3 | ±448 | Weights/activations (more precision) |
| **E5M2** | 5 / 2 | ±57,344 | Gradients (more range) |

FP8 is floating point, so it handles outliers far better than INT8 with simple per-tensor or per-channel scales. It needs Hopper/Ada-class hardware (H100, L4, L40S) for native tensor-core support **[verify L4 FP8]**. It's near-lossless for most models and is the default "first quantization to try" on H100.

### 8.7 Decision table

| Situation | Choice | Why |
| --- | --- | --- |
| H100/L40S, throughput-oriented | FP8 W8A8 (+ FP8 KV) | Speeds both prefill and decode; minimal loss |
| L4 / A10 / consumer GPU, latency at low batch | INT4 AWQ/GPTQ weight-only | Decode is bandwidth-bound; 4× fewer bytes |
| CPU / Apple Silicon | GGUF (llama.cpp k-quants) | Kernels built for those targets |
| Fine-tuning on a small GPU | NF4 (QLoRA) | A training format, not a serving format |

**Always re-run your eval suite after quantizing.** Losses are uneven: math, long-context retrieval, low-resource languages and tool-call argument accuracy degrade first. In Tracebase P6 terms, a quantized model is a new "version" that must pass the gate.

---

## 9. Structured output in serving engines

Constrained decoding [AI-03 §4] has a real cost inside the server:
- At each step, compute a mask over the vocabulary (128k–256k tokens) of tokens allowed by the grammar state. Naively that's a full vocabulary scan per step per sequence, on the CPU, while the GPU waits.
- **XGrammar** splits tokens into *context-independent* ones (their validity depends only on the grammar position, so it's precomputed into a cache) and *context-dependent* ones (checked at runtime with a persistent parsing stack). It also overlaps mask computation with the GPU forward pass **[verify]**.
- **Jump-forward decoding** (SGLang): when the grammar admits exactly one continuation (e.g. `{"name": "` after a fixed key), emit those tokens directly without sampling.
- **Failure modes:**
  - Complex schemas (deep unions, huge enums) blow up compile time and the first request stalls. Cache compiled grammars by schema hash.
  - Constraining tokenization can push the model into low-probability token sequences ("token healing" issues), which hurts quality.
  - Per-request grammar compilation is a CPU bottleneck under load.

---

## 10. Multi-GPU parallelism: what each costs

| Strategy | Split | Communication | Use when | Cost |
| --- | --- | --- | --- | --- |
| **Data parallel (replicas)** | Whole model per GPU group | None between replicas | Model fits; scale QPS | Memory duplicated |
| **Tensor parallel (TP)** | Each matmul split across GPUs (Megatron: column-parallel then row-parallel) | **All-reduce of activations twice per layer** (after attention, after MLP) | Model doesn't fit on one GPU; latency matters | Needs NVLink-class bandwidth; scales poorly beyond one node (8 GPUs) |
| **Pipeline parallel (PP)** | Layers split into stages | Activations passed stage to stage (point-to-point) | Very large models across nodes | Pipeline **bubbles**; in training the bubble fraction is ≈ (p−1)/(m+p−1) for p stages and m microbatches; in serving it adds per-stage latency |
| **Expert parallel (EP)** | MoE experts spread over GPUs | **All-to-all** to dispatch tokens to experts and combine results | Large MoE models | Load imbalance (hot experts); all-to-all latency |
| **Context/sequence parallel** | Sequence split across GPUs | Ring attention exchanges | Very long contexts | Complex; specialized |

**TP's hidden cost:** each decode step does 2 × n_layers all-reduces. For 80 layers that's 160 collective ops per token, each with fixed latency. Over PCIe (no NVLink), TP can make decode *slower* than one quantized GPU. **Prefer quantizing to fit on one GPU over TP on PCIe.**

**Failure modes:** NCCL hangs (one rank crashes and the others block forever, so set timeouts and health checks per rank); mismatched driver/NCCL versions across nodes; topology mistakes (TP across a slow interconnect).

---

## 11. Disaggregated prefill/decode

**Why:** prefill and decode interfere (§2). One pool must compromise between the TTFT and ITL SLOs.

**Design (DistServe, OSDI 2024; Splitwise, ISCA 2024; Mooncake):**
- A prefill pool computes the prompt's KV and **transfers the KV cache** to a decode pool, which generates tokens.
- Each pool is sized and parallelized independently. Prefill might use TP for fast TTFT; decode uses large batches for throughput. Pools can even use different GPU types (compute-rich for prefill, bandwidth-rich for decode).
- **Optimizes goodput:** requests per second that meet *both* SLOs, rather than raw throughput.

**Costs:** KV transfer bandwidth (an 8k-token KV for an 8B model ≈ 1 GiB, which needs RDMA/NVLink-class links), more complex scheduling and failure handling, and lower benefit for short prompts.

**Ecosystem:** NVIDIA Dynamo, llm-d (Kubernetes-native, with vLLM), SGLang PD disaggregation **[verify]**. Relevant once you're at fleet scale; for your projects, know *why* it exists.

---

## 12. LoRA serving at scale

Multi-LoRA (Punica / S-LoRA ideas): keep one base model resident and load many small adapters (MBs each). Batch requests for *different* adapters together using custom kernels (segmented gather matmul), with adapters paged in from host memory on demand.

**Trade-offs:**
- Adapter rank and count affect step time.
- Cold adapters add swap-in latency.
- Prefix-cache hashes must include the adapter id (§5.7).

This is the per-tenant fine-tuning story from [AI-10 §3].

---

## 13. Autoscaling and cold starts: GPU edition of your Lambda lessons

### 13.1 Cold-start anatomy (each stage can take minutes)

```
1. Capacity: get a GPU node (cloud GPU stockouts are real; Kubernetes node provisioning ~minutes)
2. Image pull: CUDA + PyTorch + engine images are often 5–15 GB
3. Weight fetch: 16 GB (8B bf16) from object storage — bounded by network/storage throughput
4. Weight load: deserialize → copy to HBM (safetensors enables mmap/zero-copy loads)
5. Engine init: allocate KV block pool, capture CUDA graphs for common batch sizes, compile kernels
6. Warmup: first requests trigger lazy initializations — send synthetic warmup requests before taking traffic
```

**CUDA graphs:** a decode step launches hundreds of small kernels, and CPU launch overhead (µs each) becomes significant at small batch. A CUDA graph records the whole sequence once per batch-size bucket and replays it with one launch. That costs startup time and memory; skipping it costs ITL.

**Mitigations:**
- Bake weights into the image, or put them on fast local SSD / a persistent volume.
- Image streaming (GKE) or lazy-pull snapshotters.
- Parallel/streaming weight loaders (e.g. Run:ai Model Streamer) **[verify]**.
- Keep min replicas ≥ 1 for latency-sensitive paths.
- Readiness probes must gate on "engine ready," not "process started."

### 13.2 Scaling signals

| Signal | Verdict |
| --- | --- |
| CPU utilization | Useless (the GPU is the bottleneck) |
| GPU utilization % | Misleading: a memory-bound decode shows "100%" while doing very few FLOPs |
| **Waiting requests (queue depth)** | Good primary signal |
| **KV-cache utilization** | Good: approaching 100% means preemption is imminent |
| TTFT / ITL percentiles | SLO signal; reacts late |

Add hysteresis and cooldowns. Scaling up takes minutes, so scale on *leading* indicators (queue depth) and keep headroom.

### 13.3 Load balancing for LLMs

Round-robin ignores two things: (1) requests vary 1000× in cost, and (2) **cache locality**.

| Policy | Mechanism | Trade-off |
| --- | --- | --- |
| Least outstanding requests/tokens | Route to the least-loaded replica | Ignores cache |
| **Prefix-affinity** (consistent hashing on the prompt prefix / session id) | Same prefix → same replica → prefix-cache hits | Hot prefixes overload one replica, so you need bounded-load consistent hashing |
| **KV-aware routing** | The router knows (or queries) each replica's cached blocks and scores load × cache hit | Best TTFT; needs cache-state gossip |

**Products:** GKE Inference Gateway, llm-d's scheduler, NVIDIA Dynamo's router **[verify]**.

---

## 14. Failure modes catalogue (symptom → cause → fix)

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Latency fine at 10 RPS, falls off a cliff at 15 | KV cache full → preemption thrash | Lower concurrency/`max_model_len`, FP8 KV, admission control, scale out |
| ITL spikes when someone sends a huge prompt | Long prefill blocking decodes (no or too-large chunked prefill) | Enable chunked prefill; tune token budget; cap prompt length; disaggregate |
| OOM at startup | `gpu_memory_utilization` too high next to other processes, or CUDA-graph memory | Lower utilization; fewer graph sizes |
| OOM mid-run (rare with paging) | Huge `n`/beam, giant vocab logits buffers, multimodal inputs | Cap `n`, limit images, check logits processors |
| Low GPU throughput, high CPU | Tokenization/detokenization or grammar masking in Python | Separate API-server processes, faster tokenizers, grammar caching |
| p99 TTFT terrible, p50 fine | Queueing behind long requests; bursty arrivals | Priority/SLO-aware scheduling, separate pools for long prompts, autoscale on queue depth |
| Quality drop after "optimization" | Quantization, FP8 KV, speculative-decoding config error, wrong chat template | Run the eval gate on every serving config change |
| Outputs differ run to run at temp 0 | Batch composition changes numerics (different kernels/tilings per batch size) | Accept it; or batch-invariant kernels if determinism is a requirement **[verify]** |
| Multi-GPU server hangs | One rank died; NCCL collective waiting | Per-rank health checks, NCCL timeouts, restart the whole group |
| Prefix cache hit rate ~0 | A dynamic token (timestamp/user id) early in the prompt | Move dynamic content to the end |

---

## 15. Benchmarking methodology (where most published numbers lie)

1. **Open-loop vs closed-loop load.** Closed-loop clients (N users each waiting for a response before sending the next) slow down when the server slows down, which hides overload. This is **coordinated omission**, the same trap as in classic load testing with k6. Use open-loop arrivals (Poisson at a target RPS) to measure SLO compliance.
2. **Realistic length distributions.** Fixed 128-in/128-out benchmarks hide KV pressure and prefill/decode interference. Sample prompt and output lengths from your real traces (Tracebase spans!).
3. **Don't force output length unrealistically.** `ignore_eos`-style benchmarks measure a different workload than real stopping behavior.
4. **Cache state.** Report cold vs warm prefix cache separately; a repeated benchmark prompt gives fake 100% hit rates.
5. **Report percentiles and goodput.** p50/p95/p99 TTFT and ITL, and **goodput = requests/s meeting all SLOs**. Throughput at an unacceptable latency is meaningless.
6. **Warmup excluded, steady state measured, client not the bottleneck** (check the client's CPU).
7. **Same quality.** Comparing a quantized/speculative config against a baseline without re-running evals compares different products.

Tools: vLLM's benchmark scripts, `guidellm`, NVIDIA `genai-perf` **[verify]**. Your k6 experience transfers directly: these are the same principles, with tokens instead of requests.

---

## 16. Self-hosting economics

```
$ per 1M output tokens = GPU $/hour ÷ (aggregate tokens/sec at SLO × 3600) × 1e6
Example: L4 at ~$0.70/h [verify], 600 tok/s aggregate at SLO
→ ≈ $0.32/M at 100% utilization; at 30% average utilization → ≈ $1.08/M
```

**Utilization is the whole game.** APIs pool demand across thousands of customers, so they're always "at high utilization"; you aren't. Self-hosting wins when:
- traffic is high and steady,
- you need a fine-tuned or open model,
- data can't leave your network (an FDE classic),
- or latency control matters more than cost.

Add engineering time and on-call to the comparison. A 2-engineer-month serving project costs more than most startups' annual API bill.

---

## 17. GCP/AWS serving map (details in [AI-12])

| Option (GCP) | AWS analogue | Use |
| --- | --- | --- |
| Vertex AI Gemini API | Bedrock | No serving; pay per token |
| Vertex AI Model Garden endpoints (vLLM containers) | SageMaker endpoints / Bedrock custom model import | Managed open-model hosting |
| Cloud Run with GPUs (L4) | (no direct equivalent; ECS on GPU EC2 / SageMaker serverless has no GPU) **[verify]** | Spiky, small models, scale to zero |
| GKE + GPU node pools + Inference Gateway | EKS + GPU nodes | Fleet-scale vLLM/SGLang |
| TPUs (vLLM-TPU / JetStream) | Inferentia/Trainium (Neuron) | Accelerator-specific cost wins **[verify]** |

## 18. Papers / sources (read the abstract + figures + method)

Orca (OSDI '22) · vLLM/PagedAttention (SOSP '23) · FlashAttention 1/2/3 · Flash-Decoding (blog) · SGLang (RadixAttention) · Speculative decoding (Leviathan '23; Chen '23) · Medusa · EAGLE · LLM.int8() · SmoothQuant · GPTQ · AWQ · GQA · DeepSeek-V2 (MLA) · DistServe · Splitwise · S-LoRA · XGrammar · "Making Deep Learning Go Brrrr From First Principles" (Horace He, the roofline intuition) · vLLM docs: architecture, scheduler, prefix caching.

## You must be able to explain

1. Using arithmetic intensity, why decode is memory-bound and prefill compute-bound, and why batching helps weights but not KV reads.
2. FlashAttention's online softmax, and why recomputation is a win.
3. PagedAttention: block tables, copy-on-write, and what preemption-by-recompute costs.
4. Chunked prefill: the problem it solves and the knob that trades TTFT against ITL.
5. Why speculative decoding preserves the exact distribution, and when it stops helping.
6. Why INT8 activations broke at scale (outliers), and how SmoothQuant, GPTQ and AWQ each respond.
7. The TP all-reduce cost, and why quantizing to one GPU often beats TP over PCIe.
8. How you'd benchmark a serving stack without coordinated omission, and what goodput is.
9. Every row in the failure table: symptom → cause → fix.

## Build task (half day, ties to Tracebase P6)

Serve a 1–3B model with vLLM on a free Colab/Kaggle GPU or a Cloud Run L4. Run an **open-loop** benchmark at 3 arrival rates with a length distribution taken from Tracebase spans, and record p50/p95 TTFT and ITL, goodput, KV-cache usage and preemptions. Then change one knob at a time (chunked-prefill budget, an AWQ checkpoint, prefix caching with a shared 2k-token system prompt, n-gram speculation) and run your Tracebase eval suite against each config. Write one ADR per kept change.
