# 09 · PyTorch Internals + Build a Tiny GPT

Goal: understand what PyTorch actually does when you train a transformer, why training recipes look the way they do (AdamW, warmup, bf16, gradient clipping), how training fails and how to debug it, and how it scales to many GPUs. The tiny GPT in §4 is the hands-on anchor: every later section points back to a line of it.

You have the DL theory. This doc is about the **machinery and the engineering decisions**.

---

## 1. Tensors: what's really in memory

### 1.1 Storage, shape, stride, offset

A tensor is a **view**: metadata over a flat 1-D **storage** buffer (on CPU or GPU).

```
storage:  [a b c d e f]            (6 contiguous floats)
x = shape (2,3), stride (3,1), offset 0      → x[i,j] = storage[offset + 3i + 1j]
x.T = shape (3,2), stride (1,3), offset 0    → same storage, no copy
x[:, 1] = shape (2,), stride (3,), offset 1  → same storage, no copy
```

- **Views** (`view`, `transpose`, `permute`, slicing, `expand`, `squeeze`) only change the metadata. They're O(1) and share memory: writing through a view mutates the original.
- **Contiguous** means the strides match row-major layout. `transpose` produces a non-contiguous view, and many kernels need contiguous input, so either they copy internally or you call `.contiguous()` (a real copy).
- `view()` requires a stride-compatible layout and fails otherwise. `reshape()` returns a view if possible and copies if not. That's why the GPT code does `y.transpose(1,2).contiguous().view(B,T,C)`: after the transpose the memory is head-major, and merging heads needs a real re-layout.
- `expand()` creates stride-0 dimensions, a "virtual" broadcast with no memory cost. Writing into an expanded tensor is undefined behavior.

**Why you care:** memory spikes come from hidden copies (`.contiguous()`, `.float()`, implicit dtype promotion), and silent bugs come from in-place writes through views that autograd needed (§2.4).

### 1.2 Dtypes and devices

- Default dtype is fp32. Mixing dtypes triggers **type promotion** (fp16 + fp32 → fp32), which can silently double memory.
- `.to(device)` copies host↔device. On CUDA, kernel launches are **asynchronous**: Python returns immediately and the GPU runs a queue. Consequences: (1) naive timing with `time.time()` measures launch time, not compute, so call `torch.cuda.synchronize()` before reading a timer; (2) an error surfaces at a later, unrelated line (set `CUDA_LAUNCH_BLOCKING=1` to debug); (3) `.item()`, `.cpu()` and `print(tensor)` force a sync, so calling them every step stalls the pipeline.
- Pinned (page-locked) host memory + `non_blocking=True` lets host→device copies overlap with compute.

### 1.3 The dispatcher (why one `torch.add` works everywhere)

Calling `torch.add(a, b)` doesn't run one function. It goes through the **dispatcher**, which picks an implementation from a stack of *dispatch keys*: Autograd (record the op for backward) → Autocast (maybe cast dtypes) → the backend kernel (CPU / CUDA / MPS / …). Each layer does its job and redispatches down the stack. That's how the same model code gets autograd, autocast and device-specific kernels without you writing any of it, and it's the hook point for `torch.compile`, quantization backends and custom ops.

---

## 2. Autograd: how gradients really get computed

### 2.1 Graph construction (forward)

When any input has `requires_grad=True`, every op:

1. computes its output, and
2. attaches a `grad_fn` node to the output (e.g. `MulBackward0`) that stores **what it needs for the backward pass** (often the inputs, sometimes the outputs) and links to the `grad_fn`s of its inputs.

The result is a **dynamic DAG built as the code runs** (define-by-run). Python control flow (`if`, loops) is fine, because the graph is whatever actually executed.

**Leaf tensors** are tensors you created directly (parameters). Their gradients accumulate into `.grad`. Non-leaf (intermediate) tensors don't keep `.grad` unless you call `retain_grad()`.

### 2.2 Backward traversal

`loss.backward()`:

1. Starts with gradient 1.0 at the loss (a scalar).
2. Walks the graph in **reverse topological order**. Each node computes vector–Jacobian products: given dL/d(output), it produces dL/d(inputs). It never materializes a full Jacobian.
3. When a tensor feeds multiple consumers (e.g. the residual stream `x` feeds attention *and* the skip connection), the incoming gradients are **summed**.
4. Writes into leaf `.grad` by **accumulating** (`+=`).
5. **Frees the graph** (the saved tensors) as it goes, unless `retain_graph=True`. That's why calling backward twice errors out.

### 2.3 Why `zero_grad()` exists: accumulation is a feature

Because `.grad` accumulates, you must clear it each step. Accumulation is deliberate: it enables **gradient accumulation**, where you run K micro-batches, call backward K times (dividing each loss by K), then call `opt.step()` once. That simulates a batch K× larger in the memory of one micro-batch. `zero_grad(set_to_none=True)` sets `.grad=None` instead of filling zeros, which saves a memory write and lets the optimizer skip params that got no gradient.

### 2.4 Saved tensors and in-place ops

Ops save what they need for backward. `relu` saves its output, `matmul` saves both inputs, softmax saves its output. If you modify a saved tensor in place afterwards, autograd's **version counter** detects it and raises `one of the variables needed for gradient computation has been modified by an inplace operation`. Fix it by using the out-of-place op. In-place ops save memory only when nothing downstream needs the old value.

### 2.5 `no_grad` vs `inference_mode` vs `detach`

| Tool | Effect | Use |
| --- | --- | --- |
| `torch.no_grad()` | Ops don't record graph nodes | Eval loops, generation, manual weight updates |
| `torch.inference_mode()` | Like no_grad, plus skips version-counter/view tracking; tensors created inside can never enter autograd | Pure inference servers (slightly faster) |
| `x.detach()` | New view of x, cut out of the graph | Stop gradient flow (targets, EMA, logging) |
| `model.eval()` | **Unrelated to gradients**: switches dropout/batchnorm behavior | Always together with no_grad for eval |

A classic bug: forgetting `model.eval()` during evaluation, so dropout stays on and the val loss is noisy and too high. The reverse bug: forgetting `model.train()` afterwards.

---

## 3. Memory anatomy of training

For P parameters, mixed-precision training with AdamW holds:

| Component | Bytes/param | Why |
| --- | --- | --- |
| Weights (bf16 working copy) | 2 | Forward/backward compute |
| Gradients | 2 (bf16) or 4 | One per param |
| fp32 master weights | 4 | Small updates (lr·g ≈ 1e-6 relative) vanish if added to bf16 weights directly, because bf16 has only ~3 significant decimal digits |
| Adam m (1st moment) | 4 | Running mean of gradients |
| Adam v (2nd moment) | 4 | Running mean of squared gradients |
| **Total (model states)** | **~16** | Before activations |

Plus **activations**: every tensor saved for backward, for every layer, for the whole batch. For a transformer, activation memory scales with `batch × seq_len × d_model × n_layers` (plus `batch × heads × seq_len²` for attention scores if they're materialized, which FlashAttention avoids). At long sequence lengths, **activations dominate** model states.

Levers, and what each costs:

| Lever | Saves | Costs |
| --- | --- | --- |
| Smaller micro-batch + gradient accumulation | Activations | Throughput (less parallelism per step) |
| **Activation (gradient) checkpointing** | Activations: keep only the block inputs, recompute the block forward during backward | ~30–40% more compute (one extra forward) |
| FlashAttention / SDPA | The O(T²) attention matrix | None (it's faster too) |
| 8-bit optimizers (bitsandbytes) | Adam states 8 → ~2 bytes/param | Slight instability risk |
| ZeRO/FSDP sharding (§9) | Model states split across GPUs | Communication |
| LoRA/QLoRA (doc 10) | Grads + optimizer states only for adapters; a 4-bit base | Capacity limits |

The ordering intuition: first find out whether you're bound by model states or by activations (`torch.cuda.max_memory_allocated()`, or the memory snapshot tool), then apply the matching lever.

---

## 4. The tiny GPT (character-level, ~0.8M params)

Tested: runs on CPU, initial loss ≈ ln(V), and the loss falls steadily. Data: any ~1 MB text file as `input.txt` (e.g. Tiny Shakespeare). Save as `gpt.py`.

```python
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
B, T = 32, 128            # batch size, context length (block size)
C, H, L = 128, 4, 4       # embedding dim, heads, layers
lr, steps, dropout = 3e-4, 3000, 0.1
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

# ---------------- data / tokenizer ----------------
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data)); train, val = data[:n], data[n:]

def get_batch(split):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i+T] for i in ix])          # (B, T)
    y = torch.stack([d[i+1:i+T+1] for i in ix])      # (B, T)  targets = inputs shifted by one
    return x.to(device), y.to(device)

# ---------------- model ----------------
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(C, 3 * C)               # project to Q, K, V at once
        self.proj = nn.Linear(C, C)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                            # x: (B, T, C)
        Bx, Tx, _ = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)        # each (B, T, C)
        # split into heads: (B, H, T, C/H)
        q, k, v = (t.view(Bx, Tx, H, C // H).transpose(1, 2) for t in (q, k, v))
        # softmax(QK^T / sqrt(d)) V with a causal mask; uses fused kernels when available
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(Bx, Tx, C)   # merge heads
        return self.drop(self.proj(y))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.attn = CausalSelfAttention()
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))               # pre-norm + residual
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, C)
        self.pos = nn.Embedding(T, C)                # learned absolute positions (real models use RoPE)
        self.blocks = nn.Sequential(*[Block() for _ in range(L)])
        self.ln_f = nn.LayerNorm(C)
        self.head = nn.Linear(C, V, bias=False)
        self.head.weight = self.tok.weight           # weight tying (input/output embeddings shared)
        self.apply(self._init)                       # GPT-2 style init; default N(0,1) embeddings make initial loss huge

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):            # idx: (B, T)
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))   # (B, T, C)
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)                        # (B, T, V): next-token scores at EVERY position
        loss = None if targets is None else F.cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=1.0, top_k=None):
        for _ in range(max_new):
            ctx = idx[:, -T:]                        # crop to context window
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature  # last position only
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)        # sample
            idx = torch.cat([idx, nxt], dim=1)       # append, loop (autoregressive)
        return idx

model = GPT().to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params")
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

@torch.no_grad()
def eval_loss():
    model.eval(); out = {}
    for s in ("train", "val"):
        out[s] = sum(model(*get_batch(s))[1].item() for _ in range(20)) / 20
    model.train(); return out

for step in range(steps):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 300 == 0: print(step, eval_loss())

start = torch.tensor([encode("\n")], device=device)
print(decode(model.generate(start, 500, temperature=0.8, top_k=20)[0].tolist()))
torch.save(model.state_dict(), "tiny_gpt.pt")
```

### 4.1 Why each design choice in the code exists

| Line | Choice | Why this over the alternative |
| --- | --- | --- |
| `y = d[i+1:...]` | Shifted targets | One forward pass trains T predictions in parallel (teacher forcing). An RNN-style step-by-step loop would serialize them |
| `qkv = Linear(C, 3C)` | Fused projection | One big matmul beats three small ones (better GPU utilization, fewer kernel launches) |
| `is_causal=True` | Causal mask inside SDPA | Lets the kernel skip masked blocks entirely rather than computing then masking |
| `x + attn(ln(x))` | **Pre-norm** residual | Post-norm (original Transformer) needs careful warmup and destabilizes deep stacks; pre-norm keeps an identity path for gradients through the residual stream, so deep models train stably. Cost: the final `ln_f` is needed |
| `4*C` MLP + GELU | FFN expansion | Most of the parameters and "knowledge" live here. Modern models use **SwiGLU** (gated) at ~8/3·C, which is empirically better per FLOP |
| `nn.Embedding(T, C)` positions | Learned absolute | Simple, but can't extrapolate beyond T. **RoPE** encodes *relative* position by rotating Q/K, so it generalizes better and supports context-extension tricks |
| `LayerNorm` | Normalization | Modern models use **RMSNorm** (no mean subtraction, no bias): cheaper, equally stable |
| Weight tying | Shared embed/unembed | Saves V·C params (big when V≈100k+) and regularizes. Many large models untie them for capacity |
| `std=0.02` init | Small init | Default `nn.Embedding` init is N(0,1). Tied to the head, that produces logits with std ≈ √C ≈ 11, so the initial loss was ~74 instead of ln(V). GPT-2 also scales residual-output projections by 1/√(2L) so the residual-stream variance doesn't grow with depth |
| `clip_grad_norm_(…, 1.0)` | Global norm clipping | Rare huge-gradient batches (loss spikes) would otherwise blow up the Adam states. Clipping by *global* norm preserves the gradient direction |
| `AdamW(weight_decay=0.1)` | Decoupled weight decay | See §5 |
| `Dropout(0.1)` | Regularization | Matters on tiny data. Large pretraining runs often use 0, because data is effectively infinite and they don't overfit |
| `generate` recomputes everything | No KV cache | Makes each new token O(T) forwards instead of O(1) incremental. Exercise 3 fixes it, and doc 11 explains why it's the #1 serving optimization |

### 4.2 Reading the loss

- **Init:** with a near-uniform output, loss = −ln(1/V) = ln(V). Check this first. If it's far off, your init or output layer is wrong (exactly what the std-0.02 fix addresses).
- **Units:** loss is nats per token; perplexity = e^loss ("the model is as uncertain as choosing among e^loss tokens"). Bits per character = loss / ln 2, which lets you compare char-level models across tokenizers.
- **Train vs val gap:** a gap growing over time is overfitting. Both high and flat is underfitting, a bug, or a learning rate that's too low or too high.

---

## 5. Optimizers and schedules

### 5.1 Adam mechanics

Per parameter:

```
m = β1·m + (1−β1)·g              # momentum: smoothed gradient direction
v = β2·v + (1−β2)·g²             # per-param gradient scale
m̂ = m/(1−β1^t), v̂ = v/(1−β2^t)   # bias correction (m, v start at 0)
θ = θ − lr · m̂ / (√v̂ + ε)
```

The update is roughly **sign-like with magnitude ≈ lr**, *normalized per parameter*. That's why Adam works across layers whose gradient scales differ by orders of magnitude (embeddings vs MLP weights), where SGD would need per-layer tuning. Typical LLM values: β1=0.9, β2=0.95 (lower than the default 0.999, so v reacts faster to gradient-scale shifts and loss spikes are less likely), ε=1e-8.

### 5.2 Why AdamW (decoupled weight decay)

L2 regularization adds λθ to the gradient. In Adam that term gets **divided by √v̂**, so parameters with large gradients get *less* effective decay, which isn't what you wanted. **AdamW** applies decay directly to the weights (`θ -= lr·λ·θ`), outside the adaptive scaling, so every weight decays uniformly (Loshchilov & Hutter). Common practice: don't decay biases, LayerNorm weights or (sometimes) embeddings. The code above decays everything for simplicity; nanoGPT splits parameter groups.

### 5.3 Learning-rate schedules

- **Warmup** (linear from ~0 over the first 1–5% of steps): early on, Adam's v estimates are based on few samples and the weights are random, so full-size updates can push the model into a bad region or spike the loss. Warmup also matters more with post-norm.
- **Cosine decay** to ~10% of the peak: a large lr explores, and a small lr settles into a sharper minimum. Most of the final loss improvement comes during the decay.
- **WSD (warmup–stable–decay):** hold a constant lr, then decay briefly at the end. Popular because you can branch checkpoints off the stable phase and decay them at any token budget, without committing to a total step count up front.
- **Rule of thumb:** larger models need *smaller* peak lr. Batch size and lr interact: larger batches tolerate a larger lr, up to the "critical batch size", beyond which there are diminishing returns.

---

## 6. Mixed precision internals

| Format | Exponent bits | Mantissa bits | Range | Precision |
| --- | --- | --- | --- | --- |
| fp32 | 8 | 23 | ~1e±38 | ~7 digits |
| fp16 | 5 | 10 | ~6e-5 … 65504 | ~3 digits |
| **bf16** | 8 | 7 | same as fp32 | ~2–3 digits |
| fp8 (E4M3 / E5M2) | 4 / 5 | 3 / 2 | narrow | very low |

- **fp16's problem is range.** Small gradients underflow to 0 and large activations overflow to inf. That's why **loss scaling** exists: multiply the loss by S (e.g. 2¹⁶) so the gradients sit in range, unscale before the optimizer step, and if any grad is inf/NaN, skip the step and halve S (`GradScaler` does this dynamically).
- **bf16 keeps fp32's range**, so no loss scaling is needed. It loses precision instead, which is fine for activations and gradients, but not for accumulating tiny weight updates. Hence the fp32 master weights (§3). bf16 is the default on A100/H100/TPU. Use fp16 + GradScaler on older GPUs (T4, V100), which lack fast bf16.
- **Autocast** (`torch.autocast`) runs matmuls/convs in low precision and keeps precision-sensitive ops (softmax, layer norm, loss, reductions) in fp32. You don't cast the model manually.
- **Why it's faster:** tensor cores do low-precision matmuls many times faster, and half the bytes means half the memory traffic. Decode is memory-bound (doc 11), so the byte savings matter as much as the FLOPs.
- **fp8 training** (H100+) needs per-tensor scaling factors and careful recipes. Mostly frontier labs use it today.

---

## 7. Making it fast: kernels and compilation

### 7.1 Where time goes

A GPU op is either **compute-bound** (big matmuls: tensor cores busy) or **memory-bound** (elementwise ops, norms, softmax: they read and write the whole tensor for a few FLOPs). In a transformer, the many small memory-bound ops plus Python/kernel-launch overhead can eat a large share of step time. The fix is **fusion**: do several ops in one kernel, reading and writing memory once.

### 7.2 SDPA and FlashAttention

`F.scaled_dot_product_attention` is a **dispatcher** over backends: FlashAttention (fused, tiled), memory-efficient attention, and a math fallback. It picks one based on dtype, device, mask type, head dim and dropout.

FlashAttention's idea: naive attention writes the full B·H·T×T score matrix to GPU HBM (main memory), softmaxes it, reads it back, and multiplies by V. That's O(T²) memory traffic. FlashAttention **tiles** Q, K and V into blocks that fit in on-chip SRAM, computes partial softmaxes with an **online softmax** (a running max and running sum, rescaling earlier partial results when a new max appears), and never materializes the T×T matrix. The FLOPs are the same, the memory is O(T) instead of O(T²), and it's much faster because it's IO-aware. In backward it *recomputes* the attention blocks instead of storing them (a deliberate compute-for-memory trade). Failure mode: with an unusual mask or dtype, SDPA silently falls back to the slow math path. Check with the profiler, or force a backend while debugging.

### 7.3 `torch.compile`

```python
model = torch.compile(model)
```

- **TorchDynamo** intercepts Python bytecode and captures the tensor ops into a graph. Unsupported Python causes a **graph break**: it falls back to eager for that part and captures again afterwards.
- **AOTAutograd** traces the backward pass ahead of time.
- **TorchInductor** generates fused kernels (Triton on GPU, C++ on CPU).
- **Guards** check assumptions (shapes, dtypes, Python values). If a guard fails, it **recompiles**. Dynamic shapes (variable sequence length) can trigger recompile storms; mark dimensions dynamic or pad to buckets.
- Trade-off: a speedup (often 1.3–2× on training) costs compile time up front, harder debugging and occasional numerical differences. Use it for long runs and serving, and skip it for quick experiments.

### 7.4 Data loading

The GPU must never wait for data. `DataLoader(num_workers=N, pin_memory=True, persistent_workers=True)` with prefetching tokenizes and batches in background processes. For LLM pretraining, **pre-tokenize into a flat binary token file and memory-map it** (as nanoGPT does), so a batch is just random offsets, with no per-step parsing. The `get_batch` above is that pattern, done in memory. Symptom of a data bottleneck: GPU utilization dips periodically and step time varies.

### 7.5 Profiling

`torch.profiler` (with a TensorBoard/Perfetto trace) shows per-op time, kernel launches, CPU gaps and memory. Read the trace before optimizing. Common findings: a sync point (`.item()`) every step, the fallback attention kernel, dtype casts, tiny ops dominated by launch overhead (→ compile/fuse, or increase the batch size).

---

## 8. Training failure modes and how to debug them

| Symptom | Likely causes | How to confirm / fix |
| --- | --- | --- |
| Initial loss ≫ ln(V) | Bad init, missing softmax scale, wrong output layer | Print the logit std at init; it should be small |
| Loss NaN/inf immediately | lr far too high; fp16 overflow; log(0) or a division in custom code | Lower lr 10×; bf16 or GradScaler; `torch.autograd.set_detect_anomaly(True)` (slow) to find the op |
| Loss spikes mid-training then recovers or diverges | Bad batches, lr too high for the current phase, Adam v lagging (β2 too high), attention-logit growth | Log grad norm per step (spikes precede loss spikes); clip; lower β2; QK-norm; skip the batch/restore a checkpoint (how large runs handle it) |
| Loss flat from the start | Gradients not flowing: `requires_grad` off, `no_grad` left on, optimizer built before the model moved/wrapped, `zero_grad` after `backward` | Check `p.grad` is non-None and its norms are non-zero after the first backward |
| Loss plateaus early | lr too low/high; capacity too small; data bug (labels shuffled relative to inputs) | **Overfit a single batch first.** If the loss can't reach ~0 on 1 batch, it's a bug, not a hyperparameter |
| Train ↓, val ↑ | Overfitting | More data, dropout, weight decay, early stopping, smaller model |
| Val loss suspiciously low | **Leakage**: val text present in train; the causal mask is wrong so the model sees the future | Check the overlap; test the mask by perturbing future tokens: earlier logits must not change |
| Silent shape bugs | **Broadcasting:** `(B,1) - (B,)` → `(B,B)`; `view` across the wrong dims merges batch with time | Assert shapes at module boundaries; prefer `einops.rearrange` with named dims; check loss shape before `.mean()` |
| Results differ on GPU vs CPU / across runs | Non-deterministic kernels, different reduction orders | `torch.use_deterministic_algorithms(True)` for debugging; compare tolerances, not exact equality |
| OOM | Activations at long seq/large batch; memory fragmentation; holding references to graph tensors (e.g. `losses.append(loss)` instead of `loss.item()`) | Memory snapshot; checkpointing; accumulate scalars only |
| Slow step | Data loader, sync points, fallback kernels | Profiler (§7.5) |

**The single best debugging habit (Karpathy's recipe):** start tiny, overfit one batch, verify the loss at init, visualize the inputs right before they enter the model, change one thing at a time, and keep a baseline you trust.

---

## 9. Scaling: laws and parallelism

### 9.1 Scaling laws: the trade-off that shapes every model you'll use

- **Kaplan et al. (2020):** loss falls as a power law in parameters N, data D and compute C. Their fits suggested growing N faster than D for a fixed compute budget, so models were trained big and under-trained (GPT-3: 175B params on ~300B tokens).
- **Chinchilla (Hoffmann et al. 2022):** with better-controlled experiments (notably, tuning the lr schedule to each run's length), compute-optimal training scales N and D *equally*, at roughly **~20 tokens per parameter**. Chinchilla (70B, 1.4T tokens) beat much larger models at the same compute.
- **Post-Chinchilla practice:** "compute-optimal" minimizes *training* cost, but **inference** cost depends on model size and is paid forever. So modern open models are trained far past 20 tokens/param (small models on many trillions of tokens) to get the best quality per *serving* FLOP. That's why 8B models today beat older 70B models.
- **Training compute rule of thumb:** FLOPs ≈ 6·N·D (2 for forward, 4 for backward per param per token). Inference ≈ 2·N per token.
- Caveat: scaling laws predict *loss*. Downstream abilities can look jumpy ("emergent") partly because of how the metrics are thresholded.

### 9.2 Distributed training (conceptual)

| Strategy | What's split | Communication | Use when |
| --- | --- | --- | --- |
| **DDP** (data parallel) | Data; each GPU holds the full model + optimizer | All-reduce gradients each step (overlapped with backward, bucket by bucket) | The model fits on one GPU |
| **ZeRO-1** | Optimizer states sharded | Reduce-scatter grads, all-gather params | Optimizer states are the memory problem |
| **ZeRO-2** | + gradients sharded | Same order of traffic as DDP | |
| **ZeRO-3 / FSDP** | + parameters sharded; each layer's params are all-gathered just in time for forward/backward, then freed | ~1.5× DDP traffic | The model doesn't fit on one GPU |
| **Tensor parallel** (Megatron) | Each matmul split across GPUs (column/row partitioning of attention and MLP) | All-reduce *inside every layer* | Needs NVLink-speed links; within a node |
| **Pipeline parallel** | Layers split into stages across GPUs/nodes; micro-batches flow through | Activations between stages; "bubble" idle time | Very deep/large models across nodes |
| **Sequence/context parallel** | The sequence dimension | Attention needs the K/V of other chunks (e.g. ring attention) | Very long contexts |

Large runs combine these as **3D parallelism**: TP within a node, PP across nodes, DP/FSDP over replicas. The engineering trade-off is always **memory vs communication**: every sharding scheme saves memory by adding network traffic, so the interconnect topology dictates the layout. Failure modes at scale: stragglers (one slow GPU stalls the all-reduce), hardware faults (hence frequent checkpointing and automatic restart), and non-determinism across restarts.

---

## 10. Hugging Face: the bridge to real models

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")      # [verify current small model]
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype="auto", device_map="auto")
msgs = [{"role": "user", "content": "What is a KV cache?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=200, temperature=0.7, do_sample=True)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

Print `model` and map its modules to your classes: `q_proj/k_proj/v_proj/o_proj` (unfused QKV, with fewer K/V heads for GQA), `gate_proj/up_proj/down_proj` (SwiGLU MLP), `input_layernorm` (RMSNorm), and rotary embeddings. It's the same skeleton as your tiny GPT, with the modern choices from §4.1 swapped in. Print `tok.apply_chat_template(msgs, tokenize=False)` once to see the role tokens that the APIs hide from you. `model.generate` uses a KV cache by default (`use_cache=True`).

---

## 11. Exercises (each targets an internal)

1. **Strides:** create `x = torch.arange(12).view(3,4)`. Print `.stride()` and `.is_contiguous()` for `x.T`, `x[:,1]` and `x.T.contiguous()`, then verify with `data_ptr()` which ones share storage.
2. **Autograd by hand:** for `y = (w*x).sum()` with a reused `w`, predict `w.grad` after calling backward twice without zero_grad. Then verify.
3. **KV cache:** store K and V per layer and feed only the new token in `generate`. Measure tokens/sec before and after, and explain the memory cost with doc 11's formula.
4. **Mixed precision:** run with `torch.autocast(device_type=..., dtype=torch.bfloat16)`. Compare step time and `max_memory_allocated`.
5. **Schedule:** add linear warmup (100 steps) + cosine decay. Compare the loss curves against a constant lr, and try a 10× lr with and without warmup.
6. **Break it on purpose:** remove the init fix (initial loss ≈ 74); remove gradient clipping and raise the lr until spikes appear; replace `is_causal=True` with no mask and watch the val loss become impossibly low (leakage).
7. **Overfit one batch:** fix `xb, yb` and train on it until the loss goes below 0.1. That's the sanity test you'll use on every future model.
8. **Swap in modern parts:** RMSNorm, SwiGLU, RoPE. Compare val loss at equal parameter count.
9. **Profile:** `torch.profiler` on 20 steps. Find the top 3 ops and any CPU gaps.

Further reading: Karpathy's "Let's build GPT" / nanoGPT / nanochat; the PyTorch autograd mechanics notes; FlashAttention (Dao et al.); AdamW (Loshchilov & Hutter); Chinchilla (Hoffmann et al.); ZeRO (Rajbhandari et al.); "A Recipe for Training Neural Networks" (Karpathy blog).

## You must be able to explain

1. What a view is, why `transpose` needs `.contiguous()` before `view`, and where hidden copies come from.
2. How autograd builds and traverses the graph, why gradients accumulate, and how gradient accumulation exploits that.
3. The ~16 bytes/param of mixed-precision Adam training, and when activations dominate instead.
4. Why AdamW decouples weight decay; why warmup exists.
5. bf16 vs fp16, and why fp16 needs loss scaling while bf16 doesn't.
6. How FlashAttention gets O(T) memory with the same FLOPs.
7. Your debugging sequence when the loss is NaN, flat, or suspiciously good.
8. Kaplan vs Chinchilla, and why today's small models are "over-trained" on purpose.
9. DDP vs FSDP/ZeRO-3 vs tensor parallelism: what each shards, and the cost.
