# 08 · LLM Observability, Metrics, Cost, Gateways

You already run logs, metrics and traces for Dreamer. This doc goes inside the machinery (how OpenTelemetry propagates context, how metric sketches compute percentiles, how a gateway decides to retry, hedge or fail over) and then covers what changes when the workload is a stochastic, token-billed LLM. It maps to Tracebase P2 (tracing), P6 (metrics, gateway, budgets) and Conduit's audit/latency work.

---

## 1. Why LLM observability is a different problem

Classic APM answers "which service is slow or erroring?" For LLM systems you also need:

| Question | Why classic APM can't answer it |
| --- | --- |
| *What did the model actually see?* | The payload **is** the program (prompt + retrieved context + tool outputs). APM deliberately doesn't store bodies |
| *Why did it choose that tool?* | Behavior is emergent from context, so you need the full message history at that step |
| *Was the output any good?* | A `200 OK` with a wrong answer is the typical failure. Quality needs scores attached to traces (doc 06) |
| *What did it cost?* | Cost is per token, varies by model, cache state and output length, and is billed by a third party |
| *Is it getting worse?* | Model drift, prompt changes and data changes, compared across versions |

Consequences for design: (1) traces carry **large payloads**, (2) traces need **scores and versions** as first-class attributes, (3) **cost is a metric with money behind it**, so it must be exact and must not depend on trace sampling, and (4) payloads contain user data, so **privacy is part of the observability design**, not an afterthought.

## 2. Traces and spans: the data model

A **trace** is a tree (strictly, a DAG via links) of **spans** sharing a `trace_id`. A span records one operation:

| Field | Meaning |
| --- | --- |
| `trace_id` (16 bytes), `span_id` (8 bytes), `parent_span_id` | Identity and tree structure |
| name, kind | `CLIENT` (outgoing call), `SERVER` (handling an incoming call), `INTERNAL`, `PRODUCER`/`CONSUMER` (queues) |
| start/end timestamps | Wall-clock for display; durations from a monotonic clock |
| attributes | Typed key/values (model, tokens, cost, tool name…) |
| events | Timestamped annotations inside a span (e.g. "first token received", retries) |
| links | References to spans in *other* traces (fan-in, batch jobs, resumed runs) |
| status | `OK`/`ERROR` + message |

**Span taxonomy for Tracebase:** `run` (root) → `agent` (planner/worker) → `llm` / `tool` / `retrieval` / `reflection` / `approval`. Delegation = a `tool:delegate` span whose child is a worker `agent` span.

**When to use links instead of parent/child:**

- **Resumed runs:** a run that waited 3 hours for approval. Continuing the same trace makes a 3-hour "span" that breaks most UIs and tail samplers. Better: end the trace at `WAITING_APPROVAL`, and start the continuation as a new trace with a **link** back to the original. The run id ties them together in your own UI.
- **Eval runs:** one eval run fans out to 200 case runs. Each case run is its own trace, linked to the eval-run span.
- **Batch embedding jobs** (Conduit ingest): one job span links to many document traces.

## 3. OpenTelemetry internals

OTel is the vendor-neutral standard: API (what your code calls), SDK (implementation), the OTLP protocol, and the Collector.

### 3.1 The SDK pipeline

```
your code ── tracer.start_as_current_span() ──► Span (in-memory, mutable until end())
                                                   │ on end()
                                                   ▼
                                     SpanProcessor.on_end(span)
                         ┌─────────────────────────┴─────────────────────────┐
                 SimpleSpanProcessor                                 BatchSpanProcessor
           (export synchronously, blocks caller)          (bounded queue → background thread → batch export)
                                                                             ▼
                                                                  Exporter (OTLP gRPC/HTTP, console…)
                                                                             ▼
                                                                  Collector or backend
```

**BatchSpanProcessor** mechanics (defaults per spec, **[verify]** per SDK): queue size ~2048, export every ~5 s or when a batch of ~512 is ready, export timeout ~30 s. **When the queue is full, new spans are dropped.** Under load or a slow backend you silently lose spans; the SDK exposes a dropped-span count, which you should alert on. On shutdown you must call `force_flush()`/`shutdown()`, or the last batch is lost. On **Cloud Run** that matters: the instance's CPU is throttled or it's killed after the response, so flush on SIGTERM and consider CPU-always-allocated for workers.

This is the classic **observability-vs-availability trade-off**: tracing must never block or crash the request path. Dropping spans is the correct failure mode. Never block the event loop on export.

### 3.2 Context propagation: in-process

OTel stores the "current span" in a **context**. In Python that's built on `contextvars`.

`contextvars` mechanics you must know (they explain most tracing bugs):

- Each asyncio **Task** runs in a **copy** of the context taken **at task creation** (`asyncio.create_task`, `gather` and `TaskGroup` all wrap coroutines into tasks). The child sees the parent's current span as of creation. Changes the child makes don't leak back to the parent. That's why parallel tool calls under `gather` correctly become *siblings*.
- **Threads don't inherit context automatically.** `ThreadPoolExecutor.submit` / `loop.run_in_executor` run with an empty or default context, so spans created there become orphan roots. `asyncio.to_thread` **does** copy the context (it uses `contextvars.copy_context().run`). Use it, or wrap manually with `ctx = copy_context(); pool.submit(ctx.run, fn)`.
- **`ContextVar.reset(token)` must be called in the same context where `set` happened.** A failure story every Python tracing user hits: you open a span inside an **async generator** (e.g. a streaming LLM response), `yield` chunks, and the framework (FastAPI's `StreamingResponse`) iterates the generator from a *different task*. At the end, `reset` runs in a different context → `ValueError` / "Failed to detach context", or the span is closed in the wrong place. Fixes: record the span with explicit start/end (no context attach across `yield`), or keep the iteration inside one task and push chunks through a queue.
- **Callbacks** (`loop.call_soon`) run in the context captured at scheduling time.

### 3.3 Context propagation: across processes (W3C Trace Context)

```
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
             ver ─────────── trace-id (16B hex) ─────────── parent span-id (8B) ── flags (01 = sampled)
tracestate:  vendor-specific key=value list (e.g. sampling probability), optional
baggage:     separate header for app key/values (tenant=acme). Visible to every downstream service, so never put secrets/PII in it
```

- **HTTP:** a propagator *injects* `traceparent` into outgoing request headers (CLIENT span) and *extracts* it on the server (SERVER span with that parent). Auto-instrumentation for httpx, FastAPI etc. does this for you.
- **Into MCP (Tracebase → Conduit):** over Streamable HTTP, header propagation works as normal HTTP. MCP itself also has `_meta` on requests, and carrying `traceparent` in `params._meta` makes trace context survive transports with no headers (stdio) and proxies that strip headers. Proposals to standardize this exist **[verify current spec]**. Conduit should accept both and store the trace id in its audit row, which gives you a cross-system trace.
- **Through your Postgres job queue:** no headers exist, so **store `traceparent` in the job row** at enqueue (PRODUCER span) and extract it in the worker (CONSUMER span). Without this, every worker run starts an unrelated trace, and the API request that created the run is disconnected from its execution. This is the most common "my traces are broken in half" bug in queue-based systems.
- **Into the LLM provider:** you can't propagate into Google's internals. Your `llm` span is a CLIENT span, and its duration includes network + provider queue + prefill + decode (§6).

### 3.4 Sampling: head vs tail

You usually can't keep 100% of traces at scale. Two places to decide:

| | Head sampling | Tail sampling |
| --- | --- | --- |
| Decision point | At trace start (root), propagated via the `sampled` flag | After the trace completes, in the Collector |
| Mechanism | `ParentBased(TraceIdRatioBased(p))`: hashing the trace id makes the decision consistent across services without coordination | Buffer all spans of a trace for a `decision_wait` window, then apply policies (keep errors, slow, expensive, specific tenants; sample the rest) |
| Pros | Cheap; no buffering | Keeps the *interesting* traces |
| Cons | Blind: drops the rare error trace as readily as the boring one | All spans of a trace must reach the **same** collector instance (a load-balancing exporter keyed on trace id), memory to buffer, late spans after the window get a separate decision |

**LLM-specific rules:**

1. **Cost and usage accounting must never be sampled.** Emit usage as *metrics* and/or write a per-call usage row unconditionally. Traces may be sampled; money may not.
2. Agent runs are long (seconds to minutes), so tail-sampling windows must be long, which means more buffer memory. Alternatively, sample at the *run* level in your own app logic (keep 100% of failed, flagged or eval runs; X% of successful ones).
3. At Tracebase's scale, **keep 100%**. Know how you'd sample at 1M runs/day: that's the interview question.

### 3.5 The Collector

A pipeline service: **receivers** (OTLP) → **processors** (`memory_limiter` first, `batch`, `attributes`/`redaction` to strip PII, `tail_sampling`, `transform`) → **exporters** (Cloud Trace, Jaeger/Tempo, ClickHouse, Langfuse via OTLP). Why run one: it decouples apps from backends (switch vendors without redeploying apps), centralizes redaction and sampling, and buffers backend outages. Cost: another service to operate.

### 3.6 GenAI semantic conventions [verify: still evolving, "Development" status]

Standard attribute and span names so any backend can understand LLM spans:

- Span name: `{gen_ai.operation.name} {gen_ai.request.model}`, e.g. `chat gemini-2.5-flash`. Operations include `chat`, `embeddings`, `execute_tool`, `invoke_agent`.
- Attributes: `gen_ai.provider.name` (formerly `gen_ai.system`), `gen_ai.request.model`, `gen_ai.response.model` (the actual model served, which can differ from an alias), `gen_ai.request.temperature`, `gen_ai.request.max_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.id`, `gen_ai.tool.name`, `gen_ai.agent.name`.
- **Content capture is opt-in** (prompts/completions as attributes or events) precisely because of the PII and size issues.
- Metrics: `gen_ai.client.token.usage` and `gen_ai.client.operation.duration` histograms; server-side `time_to_first_token` and `time_per_output_token`.

Tracebase uses its own Postgres schema (doc projects plan §4) *named after* these conventions, plus an optional OTLP exporter. That's the portable-but-practical choice.

## 4. Trace storage: trade-offs

LLM traces are unusual: few spans per trace (10–200) but **huge, variable-size payloads** (prompts of 2k–200k tokens repeated across every LLM span of an agent, because each call resends the history).

| Store | Shape | Strengths | Weaknesses |
| --- | --- | --- | --- |
| **Postgres** (row store) | `spans` table, JSONB payloads | Transactions with run state, joins with versions/evals, one system, your existing skills | Big JSONB → TOAST, write amplification, slow aggregates over millions of rows, vacuum pressure, `DELETE`-based retention is expensive |
| **ClickHouse** (columnar) | MergeTree ordered by `(project, start_time, trace_id)` | Very fast aggregations (percentiles, cost rollups) over billions of rows; high compression on repetitive columns; cheap TTL-based retention | No efficient row updates (spans that change state need ReplacingMergeTree / append-only events), eventual merges, another system to run. Langfuse moved its trace storage from Postgres to ClickHouse (v3) for these reasons **[verify]** |
| **Object storage** (GCS/S3) | Payload blobs keyed by span id | Cheapest per GB; lifecycle rules for retention; good for raw prompts | No querying; latency on read |
| Trace backends (Tempo, Jaeger, Cloud Trace) | Trace-id lookup + search | Built for spans | Weak at payload-heavy LLM data and custom joins (evals, versions) |

**The scalable pattern:** metadata (ids, timings, tokens, cost, status, model, version) in an analytical store, **payloads offloaded** to object storage with a pointer, and **dedup the repeated prefix** (the system prompt and tool definitions are identical across spans, so store them once by content hash and reference them).

**Postgres done right at Tracebase scale:**

- **Declarative partitioning by time** (monthly or daily on `started_at`). Retention = `DROP PARTITION` (instant, no bloat) instead of `DELETE` (slow, bloats, vacuum storms).
- Payloads in a separate table (or GCS) so the hot metadata table stays narrow and cache-friendly.
- Indexes for the access paths you actually use: `(run_id)`, `(agent_version_id, started_at)`; a BRIN index on `started_at` for time scans.
- **Batched inserts** from the sink (`COPY` or multi-row insert). A row-per-span synchronous insert in the agent hot path adds latency and connection pressure (Tracebase spike P2-03).
- Interview line: "Postgres until the rollup queries hurt; then metadata to ClickHouse and payloads to GCS, with the same span schema."

## 5. Metrics internals: percentiles, histograms, sketches

### 5.1 Metric types

- **Counter** (monotonic: requests, tokens, dollars), **gauge** (current value: queue depth, active runs), **histogram** (a distribution: latency, tokens per request).
- Prometheus counters are cumulative and *rate* is computed at query time. OTel supports cumulative or delta temporality; the exporter and backend must agree.

### 5.2 Why you can't average percentiles

The p95 of the union of two distributions is **not** a function of the two p95s. Example: instance A serves 1,000 fast requests (p95 = 100 ms), instance B serves 10 slow requests (p95 = 5 s). The average of the p95s is 2.55 s. The true p95 over all 1,010 requests is ~100 ms, because the slow ones are under 1% of traffic. Averaging or summing percentiles across instances, time buckets or tenants produces meaningless numbers, and dashboards do this constantly.

The fix: store **mergeable distributions** (histograms/sketches), merge them, *then* compute the percentile.

### 5.3 Ways to store a distribution

| Structure | How it works | Error | Mergeable? |
| --- | --- | --- | --- |
| **Summary** (client-side quantiles) | Each instance computes p50/p95 over a sliding window | Exact-ish per instance | **No.** Can't aggregate across instances (the averaging trap) |
| **Fixed-bucket histogram** (Prometheus classic) | Counts per predefined bucket (`le="0.5"`…). `histogram_quantile` interpolates linearly *within* the bucket | Depends entirely on bucket boundaries. With buckets 1 s and 5 s, a "p95 = 3.2 s" is an interpolation guess | Yes (add counts) |
| **HDR Histogram** | Log-linear buckets with fixed significant digits | Bounded *relative* error over a huge range | Yes |
| **t-digest** | Clusters (centroids) that are small near the tails, large in the middle | Very accurate at extreme quantiles; no hard guarantee | Approximately |
| **DDSketch** (Datadog) | Logarithmic buckets: value v → bucket ⌈log_γ v⌉ with γ = (1+α)/(1−α) | **Guaranteed relative error α** for every quantile | Yes, exactly |
| **OTel exponential histogram** / Prometheus native histograms | Base-2 exponential buckets with a scale parameter that adapts resolution | Relative error bounded by the scale | Yes |

**For LLM latencies** (100 ms to 120 s; a wide dynamic range with long tails), fixed buckets are badly suited unless you design them carefully. Prefer exponential histograms or sketches. In Postgres for Tracebase's rollups, `percentile_cont` over raw spans per hour is fine at small scale, but store **histogram buckets** in `metrics_hourly` (not just p95) so you can merge hours into days correctly.

### 5.4 Cardinality: the thing that kills metric systems

Every unique label combination is a separate time series. Labels like `model`, `agent_version`, `tenant` (if hundreds) and `status` are fine. **`user_id`, `run_id`, `prompt_hash` and `trace_id` as metric labels** explode the series count and the bill. Per-run detail belongs in **traces/rows**, aggregates in **metrics**. Exemplars (a trace id attached to a histogram sample) bridge the two: they let you jump from a slow bucket to a concrete trace.

## 6. Latency decomposition for LLM calls

```
end-to-end (user-perceived)
├─ client → your API (network, TLS)                         few ms – 100s ms
├─ your pre-processing (auth, retrieval, prompt build)       retrieval can be 50–500 ms
├─ queue wait (your job queue, rate limiter, semaphore)      0 → seconds under load   ← often the hidden culprit
├─ LLM call (CLIENT span)
│   ├─ network + provider front door
│   ├─ provider-side queueing (load, priority tier)          invisible, varies by time of day
│   ├─ prefill (∝ prompt tokens, minus cached prefix)        ┐ together ≈ TTFT
│   └─ decode: output_tokens × TPOT (+ thinking tokens)     ┘ then streaming
├─ tool execution(s) (agents: repeat the LLM call per step)
└─ post-processing, response write
```

**Definitions, precisely:**

- **TTFT** = request sent → first *content* token received (with thinking models, decide whether the first thinking token counts, and document it).
- **TPOT / inter-token latency** = (t_last − t_first) / (output_tokens − 1).
- **Output tokens/sec (per request)** = output_tokens / (t_last − t_first). It excludes TTFT, so for a 20-token output TTFT dominates and tokens/sec is almost meaningless. Report both.
- **System throughput** = total tokens/sec across concurrent requests (doc 11).

**What makes these numbers wrong:**

- **Non-streaming calls:** no first-token timestamp, so you can only measure total latency. "Tokens/sec" computed as output/total silently includes prefill and queueing.
- **Client-side buffering:** HTTP libraries or proxies (including Cloud Run front ends, and Nginx with `proxy_buffering on`, which you know from Dreamer) can batch SSE chunks, inflating measured TTFT.
- **Clocks:** compute durations from a **monotonic** clock (`time.perf_counter_ns`). Wall-clock time (`time.time`) jumps with NTP adjustments. Never subtract timestamps taken on different machines.
- **Coordinated omission** (Gil Tene) in load tests: a closed-loop tester waits for each response before sending the next, so when the server stalls it *stops sending* and the stall never shows up in the percentiles. Use open-model (arrival-rate) load generation (k6 `constant-arrival-rate`) for LLM endpoints.
- **Averages over mixed workloads:** short classification calls and long generation calls in one histogram hide both. Segment by operation/agent role.

## 7. Cost accounting: getting it exactly right

```
cost = (input − cached_input)·p_in + cached_input·p_cached + (output + thinking)·p_out
       [+ cache storage time for explicit caches] [+ tier surcharges] [− batch discount]
```

Pitfalls, each a real way teams get bills that don't match their dashboards:

| Pitfall | Mechanism | Fix |
| --- | --- | --- |
| Streaming usage | Usage metadata often arrives only in the **final** chunk. If the client disconnects early, you never receive it, but the provider still bills the generated tokens | Record an estimate (prompt tokens counted + tokens streamed so far) marked `estimated=true`; reconcile with billing |
| Retries | Each attempt bills its input tokens (and output, if any was generated before the failure/timeout) | Record usage per attempt, not per logical call |
| Timeouts | Your timeout fired, but the provider kept generating to completion | Assume full billing for timed-out calls; prefer streaming + cancel |
| Thinking tokens | Billed as output but not returned as text | Read the dedicated usage field; include it in cost and tokens/sec |
| Cached tokens | Implicit caching discounts apply automatically; explicit caches also charge storage per hour **[verify for Gemini]** | Separate cached tokens in the schema; account cache storage as a fixed cost |
| Long-context tiers | Some models price higher when the prompt exceeds a threshold (e.g. 200k tokens) **[verify]** | Pricing function takes the prompt size, not just a flat rate |
| Tool definitions & system prompt | Count as input on **every** call of an agent loop | They're why agent cost ≈ O(steps × prefix); prefix caching matters |
| Multimodal | Images/PDF pages/audio convert to tokens at model-specific rates | Use reported usage, never your own estimate |
| Model aliases | `-latest` aliases silently move to a new model with new prices | Log `response.model`; price by the resolved model |
| Price changes | Prices change; history must not be recomputed with today's prices | `price_version` on each row (Tracebase does) |
| Blocked/failed requests | Some failures bill input tokens (e.g. safety-blocked after prefill) **[verify]** | Record usage on failures too |

**Reconciliation loop** (what makes the numbers trustworthy): a daily job compares your per-call ledger sum against the provider billing export (on GCP: Cloud Billing export to BigQuery, filtered by SKU/project/labels **[verify]**). Alert on a drift > 1–2%, and investigate by model/day. Tracebase spike P2-04 is the first version of this.

**Attribution:** tag every call with `tenant`, `feature/agent`, `agent_version`, `environment` (prod/eval/dev). Allocate shared costs (Conduit ingestion embeddings, eval runs, judge calls) explicitly; otherwise "cost per run" looks great while the eval budget explodes. The unit that matters to a customer is **cost per successful task**, not cost per call.

## 8. LLM gateway internals

A gateway (LiteLLM proxy, Portkey, or Tracebase's `ModelClient`) centralizes the concerns below. Each piece is a classic distributed-systems pattern with an LLM twist.

### 8.1 Routing

Given multiple *deployments* (provider × model × region × key) for one logical model:

- **Weighted/shuffle:** spread load according to quota.
- **Least-busy / least in-flight:** good when latency ∝ load.
- **Latency-based:** track an EWMA of TTFT per deployment and prefer the fastest. Risk: herding (everyone piles onto the fastest, which then slows down), so add randomization.
- **Usage-based (TPM/RPM aware):** track tokens per minute against each deployment's quota and route away *before* hitting 429s.
- **Cooldown:** a deployment that errors N times is excluded for T seconds (LiteLLM-style).
- **Model routing** (cost lever, doc 11 §9): choose the model by task difficulty. That's a quality decision, so it must be eval-gated.

### 8.2 Retries done right

- **Retry only retryable errors:** 429, 5xx, connection reset, timeout *before any bytes were received*. Never retry 400 (bad request, context too long) or safety blocks. Be careful with timeouts *after* streaming started (partial output, double billing).
- **Exponential backoff with full jitter:** `sleep = random(0, min(cap, base·2^attempt))`. Without jitter, clients retry in synchronized waves (thundering herd). Respect the `Retry-After` header when present.
- **Retry budgets** (Google SRE): cap retries at a fraction of total traffic (e.g. retries ≤ 10% of requests per client) plus a per-request maximum (e.g. 3). This stops an outage from tripling your load.
- **Retry amplification:** if the agent loop retries, the `ModelClient` retries, and the SDK retries internally, 3 layers × 3 attempts = up to 27 calls per logical call. **Retry at exactly one layer** (usually the gateway), and disable SDK auto-retries or account for them.

### 8.3 Circuit breakers

States: **Closed** (normal; count failures in a rolling window) → failure rate > threshold → **Open** (fail fast or fail over immediately, no calls) → after a cool-off → **Half-open** (allow a few probe requests; success → Closed, failure → Open). Why: stop wasting latency on a dead dependency and give it room to recover. LLM nuance: distinguish *quota exhaustion* (429: route elsewhere, don't count as an outage) from *provider errors* (5xx: trip the breaker).

### 8.4 Hedged requests and tail latency

From Dean & Barroso, "The Tail at Scale" (2013): with fan-out, the slowest component dominates. Hedging sends a duplicate request if the first hasn't responded by ~p95 latency and takes whichever returns first. That cuts tail latency at a small extra load, *for idempotent, cheap reads*.

For LLMs it's mostly a bad idea: a hedge **doubles cost** for that request, and non-streaming hedges are billed in full twice. Acceptable variant: hedge on **TTFT only** (if no first token within X ms, start a second streaming request on another deployment, and **cancel the loser** as soon as one produces a token). Use it only for latency-critical interactive paths, and count hedge cost in your metrics.

### 8.5 Failover semantics

- Fail over on: connect errors, 5xx, an open breaker, 429 with no capacity.
- **Behavioral equivalence isn't free:** the fallback model has different tool-call formats, schema adherence, refusal behavior and quality. A fallback that never passed your eval suite is an untested production deploy, so Tracebase requires the secondary to pass the gate (P6).
- **Partial streams:** if the primary dies mid-stream, you can't splice in another model's continuation. Restart (the user sees a reset) or fail.
- **Side effects:** failover of an *agent step* is safe only if the tools are idempotent (doc 05 §4).

### 8.6 Response caching: key design is a security decision

Exact cache key = `hash(canonical_json(model_resolved, all sampling params, system prompt, messages, tools, response_schema, tenant_id, [user_id if personalized], prompt_version))`.

- **Canonicalization:** sorted keys, stable float formatting, no request ids or timestamps. Otherwise the hit rate is zero.
- **Include everything that changes the output.** Forgetting `tools` or `response_schema` returns answers in the wrong shape. Forgetting the *resolved* model version serves stale model behavior after an upgrade.
- **Include the tenant (and the user, for personalized context).** A cache key without the tenant **is a cross-tenant data leak**: tenant B asks the same question and gets tenant A's answer, which was built from A's private context.
- **Don't cache:** temperature > 0 calls (unless variety doesn't matter), calls with side-effecting tool loops, truncated responses (`MAX_TOKENS`), safety-blocked responses, errors (that's cache poisoning: one transient failure served to everyone for the TTL), or time-sensitive answers.
- TTL plus explicit invalidation on prompt-version change.

**Semantic caching** (embed the prompt, return a cached answer if cosine similarity > τ) trades precision for hit rate:

- **False hits are inherent:** embeddings are weak at negation ("cancel my order" vs "don't cancel my order"), entities ("reset password for Alice" vs "…for Bob"), numbers ("orders over $500" vs "$5,000") and time ("this week" vs "last week") (doc 04 §2).
- Choosing τ is a precision/recall trade-off. **Measure it:** build labeled pairs (same intent / different intent), sweep τ, and plot false-hit rate vs hit rate. Most teams set τ by vibes and find out from users.
- Scope: per tenant, only non-personalized FAQ-style queries, never for agent steps. Many teams conclude that provider prefix caching plus exact caching gets most of the benefit with none of the risk.

### 8.7 Budgets under concurrency

Naive approach: check `spent < limit`, then call, then add the cost. **Race:** 50 concurrent requests all pass the check before any of them records spend, so you overshoot by up to 50× the per-request cost. Under an agent loop gone wild, that's real money.

**Reservation pattern** (two-phase, like a card pre-authorization):

1. Before the call, compute the **maximum** possible cost: known input tokens (`count_tokens`) × p_in + `max_output_tokens` × p_out.
2. **Atomically reserve:** `UPDATE budgets SET reserved = reserved + :max WHERE id = :b AND spent + reserved + :max <= limit RETURNING ...` (or a Redis Lua script). If no row is returned, reject or queue.
3. After the call, **settle**: `spent += actual`, `reserved -= max`.
4. **Leak protection:** a reservation carries a TTL. A crashed worker's reservations expire, and a reaper releases them.

Trade-offs: reserving the worst case reduces usable concurrency near the limit (make `max_output_tokens` realistic). Use **hierarchical budgets** (tenant → agent → run, all checked in one transaction). Distinguish soft limits (alert) from hard limits (block). A per-run hard cap is the cheapest protection against runaway loops.

## 9. Alerting that wakes you for the right things

### 9.1 SLOs and burn-rate alerts

- **SLI:** a ratio of good events/total (e.g. runs completing successfully within 30 s; or LLM calls with TTFT < 2 s).
- **SLO:** the target (99% over 30 days) → **error budget** = 1% of events may be bad.
- **Burn rate** = observed error rate / allowed error rate. Burn rate 1 = you'd exactly exhaust the budget in 30 days.
- **Multi-window, multi-burn-rate alerts** (Google SRE Workbook): page if the burn rate > 14.4 over 1 h *and* over 5 min (2% of the monthly budget gone in an hour; the short window confirms it's still happening, which avoids alerting on a resolved spike). Page if > 6 over 6 h and 30 min. Ticket if > 1 over 3 d and 6 h. This replaces brittle "error rate > 5% for 5 min" threshold alerts with something tied to user impact.

### 9.2 LLM-specific alerts

| Alert | Signal | Catches |
| --- | --- | --- |
| Spend rate anomaly | $/hour vs trailing baseline (e.g. > 3× the same hour last week) | Runaway agents, a prompt change that exploded the context, abuse |
| Per-run cost/steps cap hit | Count of runs terminated by budget/step limits | Loops, tool errors causing retries |
| Cache hit-ratio collapse | Cached input tokens / input tokens dropping | Someone put a timestamp or user name at the *start* of the system prompt, breaking the prefix cache |
| Finish-reason shift | `MAX_TOKENS` or `SAFETY` share rising | Truncated JSON, a model update, prompt regressions |
| Online eval drop | Sampled judge pass rate per version | Quality drift without errors |
| Policy denials spike (Conduit) | `DENIED` rate per client | Injection attacks, broken deploys |
| Dropped spans | SDK/collector drop counters | Observability blind spots |

## 10. Privacy in observability

LLM traces are the **largest concentration of sensitive data in your system**: every user question, every retrieved confidential passage, and every tool result, replicated across spans.

- **Capture policy:** decide per environment and tenant whether to store full content, redacted content, hashes only, or nothing (the GenAI semconv makes content opt-in for this reason).
- **Where to redact:** in-process before export (the data never leaves the service, but each service must implement it), or in the Collector (central, but raw data has already crossed the network). Do both for high-sensitivity tenants.
- **Access control:** viewing raw prompts is a privileged action. Separate it from viewing metrics, and audit-log trace views.
- **Retention and deletion:** short payload retention (e.g. 30 days), long metric retention. **Right-to-erasure in columnar stores is hard** (immutable parts, so deletes are heavy mutations). Design for it: put payloads in object storage under a per-tenant (or per-user) prefix so deletion is a prefix delete, and keep only ids and metrics in the analytical store.
- **Eval datasets built from production traces** inherit the same obligations. Anonymize when promoting a trace to a golden case.

## 11. Failure stories (learn from these)

**1. The runaway agent bill.** A tool started returning an error with a long stack trace. The agent retried with slightly different args on every step. The step cap was 50, the history (plus the stack traces) grew each step so input tokens grew quadratically, and the outer job retry re-ran failed runs 3 times. Over a weekend, thousands of runs did this.
*Detection:* spend-rate anomaly alert (if it existed), per-run cost distribution with a fat tail.
*Fixes:* a per-run $ cap with a reservation; duplicate-call detection; truncated tool errors; no job-level retry for runs that failed due to budget/step limits; a tenant daily hard cap.

**2. The cross-tenant cache leak.** A response cache keyed on `(model, messages)` was introduced to save cost on a FAQ bot. A later feature added RAG with tenant documents, without changing the key. Tenant B received answers containing tenant A's internal policy details.
*Analogy to cite:* OpenAI's March 2023 incident, where a bug in an async Redis client library under request cancellation caused some users to see other users' chat titles and payment details. Caches and connection reuse sit right on the isolation boundary.
*Fixes:* the tenant (and user, when personalized) in every cache key, enforced by a key-builder function with mandatory parameters; canary tests across tenants (Conduit P5 style).

**3. The retry storm.** A provider had a brief regional 5xx blip. Every worker retried immediately with no jitter, the SDK also retried internally, and the queue re-delivered jobs whose lease expired during the slow retries. Load at recovery was ~10× normal, which triggered 429s, which triggered more retries.
*Fixes:* a single retry layer with full jitter; a retry budget; a circuit breaker that fails over or sheds load; lease heartbeats that keep jobs owned during long retries.

**4. Traces broken in half.** All worker-side spans appeared as separate root traces. Cause: no `traceparent` stored in the job row. Second cause found later: `run_in_executor` for a blocking PDF parser lost context, so its spans became orphans. Fixes: §3.2–3.3.

**5. The dashboard that lied.** p95 latency "improved" after a release. In reality the release had moved long generation calls to a separate endpoint not covered by the dashboard, and the remaining p95 came from averaging per-instance p95s. Fixes: mergeable histograms; segmented metrics; check that totals (request counts) match before comparing percentiles.

## 12. What to store per LLM span (final checklist)

`trace_id, span_id, parent_id, run_id, agent_version, role, provider, model_requested, model_resolved, deployment, attempt, params (temperature, max_tokens, schema hash, tools hash), prompt_version, prefix_hash, payload_ref (input/output in blob store), finish_reason, tokens_in, tokens_cached, tokens_out, tokens_thinking, usage_estimated (bool), ttft_ms, latency_ms, output_tok_per_s, cost_usd, price_version, cache_hit (exact), failover (bool), hedged (bool), error_class, error_message (truncated), tenant, feature, environment`

## You must be able to explain

1. How trace context flows: in-process (contextvars, with the task-copy and thread caveats), across HTTP and MCP (`traceparent`, `_meta`), and through your Postgres queue.
2. Head vs tail sampling, and why cost accounting must never depend on sampled traces.
3. Why averaging p95s is wrong, and how histograms/DDSketch make percentiles mergeable.
4. TTFT vs TPOT vs tokens/sec, with five ways the measurements lie (incl. coordinated omission).
5. Ten ways a cost dashboard drifts from the bill, and the reconciliation job that catches it.
6. Retry with full jitter, retry budgets, amplification across layers, circuit-breaker states, and why hedging is usually wrong for LLMs.
7. Cache-key design as a security decision; semantic-cache false hits and how to measure them.
8. Why naive budget checks overspend under concurrency, and the reservation pattern.
9. Multi-window burn-rate alerts, and three LLM-specific alerts.
10. Postgres vs ClickHouse vs object storage for traces, and the partition/offload design.

## Build task = Tracebase P2 + P6 seed (1 day)

1. The span context manager on contextvars. Prove sibling/child correctness under `gather`, `TaskGroup` and `asyncio.to_thread`. Reproduce the `run_in_executor` orphan bug and the async-generator detach bug, then fix both.
2. Store `traceparent` in the job row; the worker continues the trace. Propagate into the Conduit MCP call (header + `_meta`), and show one trace spanning API → worker → Conduit audit row.
3. Streaming `ModelClient` recording TTFT/TPOT/tokens/cost per attempt, `price_version`, estimated usage on client disconnect.
4. `metrics_hourly` with histogram buckets (not just p95); merge two hours and show that the correct p95 differs from the average of the p95s.
5. Reservation-based run budget in Postgres; a test firing 50 concurrent calls proves no overspend.
6. An exact cache with a key builder that *requires* `tenant_id`, and a test proving tenant B never hits tenant A's entry.
