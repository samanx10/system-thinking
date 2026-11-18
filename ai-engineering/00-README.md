# AI Engineering: From Zero to Shipping

A compressed, first-principles track for a strong backend/infra engineer moving into AI engineering.
It assumes you know systems (queues, Postgres, proxies, auth, containers, cloud) and have DL theory from coursework.
It skips what you already know (DL theory, web/infra basics) and goes deep on what is new: how each mechanism works internally, why it was designed that way instead of the alternatives, and how it fails in production.

Every doc follows the same pattern: **problem → core idea → mechanism internals → trade-offs vs alternatives → production reality → failure modes and how to debug them → what you must be able to explain → build task.**

**Reading strategy:** the docs are deep (300–560 lines each). First pass: read the section headings, the "core idea" paragraphs and the "You must be able to explain" list (~30 min). Then read only the sections the current project phase needs (the map in §4), in full. Come back to the rest when a build or an interview prep session needs it.

> Dates and versions: written Nov 2026. Model names, SDK APIs and prices change monthly. Verify anything version-specific in official docs before you hardcode it. Places where this matters are marked **[verify]**.

---

## 1. What "AI engineering" actually is

| Role | What they do | Core skill | Your gap |
| --- | --- | --- | --- |
| AI application developer | Calls a model API, wires a UI | Prompting, SDKs | Small |
| **AI engineer** (your target) | Builds reliable systems *around* models: retrieval, agents, tools, evals, observability, cost, security, serving | Systems + measurement | **This track** |
| ML engineer | Trains/fine-tunes/serves models, owns data pipelines, GPUs | PyTorch, training infra, serving | Docs 09–11 give you the working core |
| ML researcher | Invents new architectures/objectives | Math, experiments | Out of scope |

The one-sentence difference between a "wrapper" and AI engineering: **an AI engineer can tell you, with numbers, whether the system got better or worse after a change, and why.** That is why evals (doc 06) and observability (doc 08) are the center of both flagship projects.

## 2. The mental model you'll reuse everywhere

An LLM is a **stateless, non-deterministic, expensive, slow function** `f(tokens) -> probability distribution over the next token`, called in a loop.

Every AI-engineering technique is a response to one of those adjectives:

| Property | Consequence | Engineering response | Doc |
| --- | --- | --- | --- |
| Stateless | It remembers nothing between calls | You manage context: history, retrieval, memory, checkpoints | 03, 04, 05 |
| Knowledge frozen at training time + no private data | Hallucinates on things it never saw | RAG, tools | 04, 05 |
| Non-deterministic | Same input, different output | Structured outputs, validation, retries, **evals** | 03, 06 |
| Emits text, can't act | Can't touch the world | Tool calling, agents, MCP | 05, 07 |
| Follows instructions in *any* text it reads | Prompt injection | Security boundaries, least privilege, approvals | 07 |
| Expensive and slow | Bills and latency explode | Caching, routing, batching, metrics, serving tricks | 08, 11 |
| General-purpose | Mediocre on narrow tasks | Prompting → RAG → fine-tuning, in that order | 10 |

If you internalize this table, you can reason about any new AI product or YC startup in 30 seconds: *which adjective is it fixing?*

## 3. Reading order

| # | Doc | Why | Time |
| --- | --- | --- | --- |
| 01 | [Python for TS/Go devs](01-python-for-ts-go-devs.md) | Both projects are Python | 3–4 h |
| 02 | [How LLMs work](02-llm-internals.md) | Everything else builds on this | 4 h |
| 03 | [LLM APIs, prompting, structured output, tool calling](03-llm-apis-and-prompting.md) | Day-one building blocks | 4 h |
| 04 | [Embeddings, vector search, RAG](04-embeddings-and-rag.md) | Conduit core | 5 h |
| 05 | [Agents](05-agents.md) | Tracebase core | 4–5 h |
| 06 | [Evals](06-evals.md) | The thing that separates you from wrapper-builders | 4–5 h |
| 07 | [MCP and AI security](07-mcp-and-ai-security.md) | Conduit gateway | 5–6 h |
| 08 | [Observability, cost, gateways](08-observability-and-cost.md) | Tracebase metrics | 4 h |
| 09 | [PyTorch + build a tiny GPT](09-pytorch-tiny-gpt.md) | Makes transformers concrete | 1 day hands-on |
| 10 | [Fine-tuning: SFT, LoRA, DPO, RL](10-fine-tuning.md) | When and how to change weights | 4 h + 1 run |
| 11 | [Inference and serving](11-inference-and-serving.md) | Where infra meets AI | 5 h |
| 12 | [GCP AI stack + AWS mapping](12-gcp-ai-stack.md) | Deploying both projects | 4 h |
| 13 | [Interviews, ecosystem, reading real repos](13-interviews-and-ecosystem.md) | Converting knowledge into offers | ongoing |

**Don't read all of it first.** Skim all of 01–03 and read their core sections fully (1–2 days), then learn just-in-time, one doc per project phase:

## 4. Doc ↔ project phase map

| Project phase | Read before building |
| --- | --- |
| Tracebase P0–P1 (skeleton, agent loop, durable runs) | 02, 03 §1–7, 05 §1–6 + §8 |
| Tracebase P2 (tracing, cost, replay) | 08 §1–7 + §12 |
| Tracebase P3 (multi-agent, reflection, MCP client) | 05 §4–5, §7, §9; 07 §1–6 |
| Tracebase P4–P5 (eval harness, gate) | 06 (all) |
| Tracebase P6 (metrics, budgets, gateway) | 08 §5–9, 11 §13.3 |
| Tracebase P7 (approvals) | 05 §8.6, 07 §9–13 |
| Conduit P1–P3 (ingest, index, answer) | 04 (all), 06 §5 (judge) |
| Conduit P4 (MCP core) | 07 §1–8 |
| Conduit P5–P7 (auth, policy, connectors, audit, approvals) | 07 §8–17 |
| Conduit P8 (security + retrieval evals) | 04 §10, 06 §9, 07 §10–13 + §18 |
| Tracebase P8 (hardening, ADK adapter) | 05 §9, 12 §6.5, 08 §10 |
| Both, deploy | 12 (all) |
| Side quests (weekends) | 09, 10, 11 |

## 5. How to learn from these docs (first-principles mode)

1. **Before reading a section, ask:** what problem would force someone to invent this? Then read and check your guess.
2. **After reading, close the doc and explain it out loud in 3 sentences.** If you can't, re-read only the "core idea" part.
3. **Build the smallest version within 24 hours.** Every doc ends with a build task sized for 1–3 hours.
4. **Break it on purpose.** Each doc lists failure modes; reproduce one per week and write what happened.
5. **Keep `notes/` in each project repo** with one paragraph per concept in your own words. That folder is your interview prep.

## 6. Glossary of the 40 terms you'll see daily

| Term | One-liner |
| --- | --- |
| Token | Unit of text the model reads/writes (~4 chars of English) |
| Context window | Max tokens (input + output) per call |
| Logits | Raw scores over the vocabulary before softmax |
| Temperature / top-p | Sampling knobs controlling randomness |
| System prompt | Instructions placed before the conversation |
| Tool / function calling | Model emits a structured request; *your code* executes it |
| Structured output | Output constrained to a JSON schema |
| Embedding | Vector representing meaning; similar meaning → nearby vectors |
| Vector DB / ANN | Index for fast approximate nearest-neighbor search |
| HNSW | The dominant ANN graph index |
| Chunking | Splitting docs into retrievable pieces |
| Hybrid search | Vector + keyword (BM25) search fused |
| Reranker | Second-stage model that rescores top candidates |
| RAG | Retrieve relevant text, put it in context, then generate |
| Grounding / faithfulness | Answer supported by provided sources |
| Agent | LLM in a loop choosing tools until a goal is met |
| ReAct | Reason → Act (tool) → Observe, repeated |
| Reflection | Model critiques its own output, then revises |
| Orchestrator / planner | Agent that delegates subtasks to worker agents |
| HITL | Human-in-the-loop approval |
| Checkpointing | Persisting agent state per step so it can resume |
| MCP | Open protocol for connecting models to tools/data |
| Prompt injection | Untrusted text hijacking model instructions |
| Eval | Repeatable test measuring model/system quality |
| Golden set | Curated inputs with expected outcomes |
| LLM-as-judge | Using a model to grade outputs |
| Regression gate | CI check blocking a worse version |
| Span / trace | One step / one whole request in observability |
| TTFT / TPOT | Time to first token / time per output token |
| Prefill / decode | Processing the prompt / generating tokens one by one |
| KV cache | Stored attention keys/values to avoid recomputation |
| Continuous batching | Adding/removing requests from a GPU batch every step |
| Quantization | Storing weights in fewer bits (int8, int4, fp8) |
| SFT | Supervised fine-tuning on input→output examples |
| LoRA / QLoRA | Train small low-rank adapters instead of all weights |
| RLHF / DPO | Aligning a model to preferences |
| RLVR / GRPO | RL from verifiable rewards; how reasoning models are trained |
| Reasoning model | Model that emits hidden "thinking" tokens before answering |
| Prompt caching | Provider reuses computed prefix; cheaper + faster |
| Distillation | Training a small model on a big model's outputs |
