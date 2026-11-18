# 03 · LLM APIs, Prompting, Structured Output, Tool Calling — Internals and Trade-offs

The building blocks of every AI system. This doc goes one layer below the SDK: what the model actually receives, what comes back over the wire, how "JSON mode" is enforced at the token level, how tool calling is learned and parsed, how provider rate limiters and caches behave, and where each of these breaks in production.

Tracebase mapping: §1–§6 are Phase 1 (`ModelClient`, tool layer, structured output); §7 and §10 feed Phase 2 (tracing/cost) and Phase 6 (gateway/caching); §11 is Phase 5 (versions as code).

---

## 1. The API shape and why it looks like this

Every provider exposes a variant of:

```
request:  model, system instructions, messages[{role, content parts}], tools[], tool_choice,
          generation config {temperature, top_p, max_tokens, stop, response schema, thinking budget}
response: content parts (text | tool calls | thinking), finish/stop reason,
          usage {input, output, cached, thinking tokens}, ids
```

Why it's shaped like a chat transcript and not a single string:

1. **Models are trained on role-delimited transcripts** (SFT and preference data are conversations). The API mirrors the training format so your input lands in-distribution.
2. **Roles carry trust.** System/developer content is trained to take priority over user content, which takes priority over tool output (the "instruction hierarchy", OpenAI 2024). A role is a trust label the model has learned to respect *statistically*, not a security boundary (doc 07).
3. **Typed parts** (text, image, tool call, tool result) let the provider serialize each one with the special tokens the model was trained on, which you can't produce yourself through a plain-text API.

**Statelessness is deliberate.** The server keeps no conversation. Each call is a pure function of the request, which makes horizontal scaling, retries and caching trivial for the provider. You pay for it: the client resends the whole history every turn, so the history is *your* state to store, trim and version. (Some newer APIs offer server-side conversation state, such as OpenAI's Responses API with `previous_response_id` **[verify]**. It's a convenience layer over the same stateless model, and it makes your traces less self-contained.)

---

## 2. What the model actually sees: chat templates

The model never sees JSON. The provider (or your inference server) renders the request into **one flat token sequence** using the model's **chat template**, then runs next-token prediction on it.

An open-model example (ChatML style, used by Qwen and others):

```
<|im_start|>system
You are an IT triage assistant.

# Tools
You may call one or more functions to assist with the user query.
<tools>
{"type": "function", "function": {"name": "get_order", "description": "Fetch one order by ID...",
  "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}
</tools>
For each function call, return a json object within <tool_call></tool_call> tags.<|im_end|>
<|im_start|>user
Where is order A17?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_order", "arguments": {"order_id": "A17"}}
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>{"status": "shipped", "eta": "2026-11-21"}</tool_response><|im_end|>
<|im_start|>assistant
```

The template ends with an open `assistant` header (the "generation prompt"), and the model continues from there. Llama 3 uses a different set (`<|start_header_id|>user<|end_header_id|>` … `<|eot_id|>`), but the idea is the same.

What this explains:

| Observation | Cause in the template |
| --- | --- |
| Tool definitions cost input tokens on every call | They're rendered as text into the system section |
| Long, wordy tool descriptions change behavior | They're literally part of the prompt |
| "The model called a tool" | It generated text such as `<tool_call>{...}`; the **server parsed** that text into a structured `tool_calls` field |
| Occasional "malformed function call" errors (e.g. Gemini `MALFORMED_FUNCTION_CALL` finish reason **[verify]**) | Generated tool-call text failed the server-side parser |
| Self-hosted models need the right "tool parser" flag in vLLM (`--tool-call-parser hermes`, `llama3_json`, …) **[verify]** | The server must know which text format this model emits |
| A wrong template silently degrades a fine-tuned model | Training and inference token layouts differ; the model is out of distribution |
| Role spoofing in user text (`<|im_start|>system`) mostly fails | Special tokens are separate vocabulary ids; typing the string produces ordinary tokens, not the control token. Providers also escape them. |

Hosted providers (Gemini, Claude, GPT) use proprietary templates you never see, but the mechanism is the same. To build intuition, print an open model's template once: `tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False)` [AI-09 §6].

### How models learn to emit tool calls

1. **Precursors:** Toolformer (Schick et al., 2023) showed a model could be self-supervised to insert API calls where they reduce perplexity. Gorilla, ToolLLM and APIGen-style pipelines produced large synthetic datasets of (instruction, tool schemas, correct calls) **[verify dataset names]**.
2. **SFT on trajectories:** conversations containing tool schemas in the system section, assistant turns that emit the call format, tool turns with results, and final answers. Loss is applied to the assistant turns only [AI-10 §4], so the model learns *when* to call, *which* tool, how to fill args from the schema, and how to use results.
3. **Preference/RL tuning** on multi-step tasks rewards correct call sequences and final outcomes. Benchmarks like BFCL (Berkeley Function-Calling Leaderboard) and τ-bench measure the result.

Consequences: argument filling is *learned pattern-matching from the schema + descriptions*. Schemas resembling common training patterns (flat objects, clear names, enums) work better than exotic ones (deep nesting, `oneOf` unions, cryptic names). And the model has no execution semantics: it doesn't know your tool is slow, costly or dangerous unless the description says so, and even then it may ignore it. Enforcement belongs in your runtime.

---

## 3. Provider differences your `ModelClient` must normalize

Shapes as of late 2026. All of these drift, so **[verify]** against the current API references.

| Concern | OpenAI (Chat Completions / Responses) | Anthropic Messages | Gemini (Gen AI SDK) |
| --- | --- | --- | --- |
| System prompt | `system`/`developer` role message; `instructions` in Responses | top-level `system` field | `system_instruction` in config |
| Assistant role | `assistant` | `assistant` | `model` |
| Tool call in output | `message.tool_calls[] {id, function{name, arguments: STRING}}` | content block `{type: tool_use, id, name, input: OBJECT}` | part `{function_call {name, args: OBJECT, id?}}` |
| Tool result in input | message `role: tool, tool_call_id` | content block `{type: tool_result, tool_use_id, content, is_error}` inside a **user** message | part `{function_response {name, response, id?}}` (role user) |
| Call ↔ result pairing | by `id` | by `id` (each `tool_use` must be answered in the next user turn, or the request is rejected) | historically by name/order; ids added later **[verify]** |
| Parallel calls | default on; `parallel_tool_calls: false` | default on; `disable_parallel_tool_use` | supported; multiple `function_call` parts |
| Forcing | `tool_choice: auto/none/required/{function}` | `tool_choice: auto/any/tool{name}/none` | `function_calling_config.mode: AUTO/ANY/NONE` + `allowed_function_names` |
| Structured output | `response_format: {type: json_schema, strict: true}` | structured outputs / forced-tool trick **[verify]** | `response_mime_type=application/json` + `response_schema` / `response_json_schema` |
| Stop reasons | `stop`, `length`, `tool_calls`, `content_filter` | `end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `refusal`, `pause_turn` | `STOP`, `MAX_TOKENS`, `SAFETY`, `RECITATION`, `MALFORMED_FUNCTION_CALL`, … |
| Thinking | reasoning items, reasoning effort | `thinking` blocks with signatures; must be passed back unchanged in tool loops | `thinking_config`; thought signatures in multi-turn tool use **[verify]** |

Normalization design for Tracebase:

```python
# Canonical internal types; adapters translate to/from provider shapes.
class TextPart(BaseModel):     kind: Literal["text"] = "text"; text: str
class ToolCallPart(BaseModel): kind: Literal["tool_call"] = "tool_call"; id: str; name: str; args: dict
class ToolResultPart(BaseModel): kind: Literal["tool_result"] = "tool_result"; call_id: str; content: str; is_error: bool = False
class OpaquePart(BaseModel):   kind: Literal["opaque"] = "opaque"; provider: str; payload: dict   # thinking blocks/signatures
class Msg(BaseModel):          role: Literal["user", "assistant", "tool"]; parts: list[TextPart | ToolCallPart | ToolResultPart | OpaquePart]
```

Hard-won rules:

- **Generate your own call ids** when the provider gives none, and keep them stable across retries. They tie spans to tool executions and idempotency keys.
- **Keep provider-opaque parts** (thinking signatures) and send them back verbatim on the next turn. Some APIs reject or degrade tool loops when they're dropped.
- **OpenAI returns `arguments` as a JSON *string*.** It can be invalid JSON, so parse it inside a try and turn failures into tool errors.
- **Cross-provider failover mid-conversation** (doc 08) requires translating history, including tool turns. Opaque parts don't translate, so failover is cleanest *between* runs, or at step boundaries with the opaque parts dropped.

---

## 4. Streaming: the wire format

Streaming exists for UX (TTFT ≪ total latency) and for early cancellation. The transport is almost always **Server-Sent Events**: a long HTTP response of `event:`/`data:` lines separated by blank lines.

**OpenAI Chat Completions** (shape):

```
data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}
data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_order","arguments":""}}]}}]}
data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"order"}}]}}]}
data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"_id\":\"A17\"}"}}]}}]}
data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
data: {"choices":[],"usage":{...}}          # only with stream_options.include_usage [verify]
data: [DONE]
```

**Anthropic** uses typed events: `message_start` → per block `content_block_start` / `content_block_delta` (`text_delta` or `input_json_delta` with `partial_json`) / `content_block_stop` → `message_delta` (stop_reason, output usage) → `message_stop`. Errors can arrive *mid-stream* as an `error` event (e.g. overloaded) after a 200 status.

**Gemini** streams successive `GenerateContentResponse` chunks; text arrives incrementally, and function calls generally arrive as complete parts **[verify]**. Usage is on the final chunk(s).

The accumulator you need (provider-agnostic idea):

```python
calls: dict[int, dict] = {}            # index -> {"id", "name", "args_buf"}
text: list[str] = []
async for ev in stream:
    for d in ev.text_deltas: text.append(d); emit_ui(d)
    for tc in ev.tool_call_deltas:     # keyed by index, fragments of a JSON string
        c = calls.setdefault(tc.index, {"id": None, "name": None, "args_buf": []})
        c["id"] = c["id"] or tc.id; c["name"] = c["name"] or tc.name
        if tc.args_fragment: c["args_buf"].append(tc.args_fragment)
# only after the stream ends:
for c in calls.values():
    c["args"] = json.loads("".join(c["args_buf"]) or "{}")     # may raise -> tool error back to model
```

Production details:

- **Never execute a tool on partial args.** Fragments split mid-token (`{"order` + `_id"…`). Parse only after the block/stream closes. (Partial-JSON parsers are fine for *displaying* progress.)
- **A 200 status doesn't mean success.** The stream can end with an error event, a `length` finish, or a dropped connection. Treat a missing terminal event as failure.
- **Timeouts are different when streaming:** use a *TTFT timeout* (no first byte in X s) plus an *idle timeout* (no chunk in Y s), not one total timeout that would kill legitimate long generations.
- **Retrying a stream** restarts generation from scratch, and you're billed for the aborted partial output. There's no resume. UI must handle "retracting" already-shown text.
- **Proxies buffer SSE** (Nginx `proxy_buffering on`, some load balancers). You know this from Dreamer's log streaming: set `X-Accel-Buffering: no` / disable buffering, and send heartbeats/comments to keep idle connections alive.
- **Usage accounting:** some providers only include usage at the end of the stream. If the client disconnects early you may never see it, so reconcile with provider billing exports [AI-08 §4].

---

## 5. Reliability: errors, retries, timeouts, rate limits

### 5.1 Error taxonomy → action

| Class | Examples | Retry? | Notes |
| --- | --- | --- | --- |
| Client error | 400 invalid request, context too long, schema unsupported | **No** | Fix input; for context overflow, trim and re-issue (that's a *different* request) |
| Auth | 401/403 | No | Alert; credentials/IAM |
| Not found | 404 model | No | Model id wrong/retired; pin versions (§11) |
| Rate limited | 429 (Gemini: `RESOURCE_EXHAUSTED`) | Yes, with backoff | **Distinguish short-window rate limit from exhausted quota/billing cap**: the latter won't clear in seconds. Read the error details and `retry-after` |
| Overloaded / server | 500, 502, 503, Anthropic 529 | Yes | Often regional or model-specific; candidates for failover (doc 08) |
| Timeout | client deadline exceeded | Yes (carefully) | Server may have completed and billed; you may double-pay |
| Safety/recitation stop | finish reason SAFETY/RECITATION/refusal | Usually no | Same input → same block. Route to a fallback path or a human |
| Truncation | finish `length`/`MAX_TOKENS` | Not as-is | Raise `max_tokens`, shrink the output (schema), or continue |
| Malformed output | invalid JSON / tool call | Yes, once, with the error fed back | Repair loop (§6.6) |

### 5.2 Backoff with jitter: why and how

Pure exponential backoff (`base·2^n`) makes clients that failed together retry together, which produces synchronized waves that re-trigger the overload (a thundering herd). **Full jitter** spreads them:

```
sleep = random.uniform(0, min(cap, base * 2**attempt))      # "full jitter" (AWS Architecture Blog, 2015)
```

Honor `retry-after` when present (it's the server telling you when its bucket refills). Cap attempts (3–5) and total elapsed time (the run's deadline).

### 5.3 Retry amplification and retry budgets

Retries multiply across layers. If your API, worker and SDK each retry 3×, one user action can fan out to 27 provider calls during an outage, so you DDoS the dependency exactly when it's weakest. Defenses:

- **Retry at one layer only.** Disable SDK auto-retries if your `ModelClient` retries (most SDKs retry by default **[verify per SDK]**).
- **Retry budget:** allow retries only while they're below ~10% of recent request volume per client (the approach described in Google's SRE book). In an outage, retries stop rather than multiply.
- **Circuit breaker** per (provider, model, region): after N consecutive failures, fail fast for a cool-down, then half-open probe. That's what makes failover fast instead of timeout-slow.
- **Deadline propagation:** pass the run's remaining time budget down. Don't start a 60 s call with 5 s left.

### 5.4 Idempotency: model calls vs tool calls

A model call has no external side effects, so retrying it is *safe but not free*: a timed-out call that actually completed is billed, and you pay again. Tool calls are the dangerous ones (doc 05 §8). Never let a transport-level retry re-execute a tool. Retries live in the model client, and tool execution is guarded by idempotency keys.

### 5.5 How provider rate limits work, and how to live under them

Providers enforce several limits at once, typically per project/org × model × region: **requests per minute**, **tokens per minute** (sometimes input and output separately), plus daily caps and concurrent-request limits **[verify per provider]**. They're usually implemented as **token buckets** (capacity C, refill rate r), which allow short bursts up to C and a sustained rate r. Key subtleties:

- **Admission happens before generation**, so output tokens must be *estimated*. Some providers count `max_tokens` against the output limit at admission. An unnecessarily large `max_tokens` can therefore make you rate-limited sooner.
- **Limits are shared by everything using the project/key:** your evals and your production traffic compete. Separate projects/keys (or Provisioned Throughput) for evals vs prod is a real isolation technique.
- **Client-side limiting must be distributed.** An `asyncio.Semaphore` limits one process. With 10 Cloud Run instances you have 10 independent semaphores. Use a shared limiter (Redis token bucket, or a Postgres-backed one at low rates) keyed by (provider, model).
- **Little's Law** sizes concurrency: in-flight requests L = throughput λ × latency W. At 5 req/s with 8 s average latency you hold ~40 concurrent calls. If the provider caps concurrency below 40, latency or queueing must give.
- **Prefer queueing to failing:** at the limit, queue work (your job queue *is* the buffer) rather than burning retries.

---

## 6. Structured output: how it's enforced at the token level

### 6.1 Three levels, again, with mechanisms

| Level | Mechanism | Guarantees |
| --- | --- | --- |
| Instruction only | Prompt says "return JSON" | Nothing |
| JSON mode | Decoder constrained to the generic JSON grammar | Syntactically valid JSON, any shape |
| Schema-constrained ("strict") | Decoder constrained to a grammar compiled from *your* schema | Valid JSON matching the supported schema subset (absent truncation/refusal) |

### 6.2 Constrained decoding, step by step

At each decoding step the model produces logits over the whole vocabulary (~100k–250k tokens). Constrained decoding inserts a **mask** before sampling:

```
logits = model(prefix)
allowed = grammar_state.allowed_tokens()        # set of token ids that keep the output a valid prefix
logits[not allowed] = -inf
tok = sample(softmax(logits / T))
grammar_state.advance(tok)                      # consume the token's characters through the automaton
```

The hard part is computing `allowed` fast for 100k+ tokens at every step:

1. **Compile the schema to a formal language.**
   - Simple schemas (flat objects, enums, bounded strings) → a **regular expression → finite-state machine** (FSM). Outlines (Willard & Louf, 2023) does this: build the FSM over characters, then **precompute an index** mapping each FSM state → the set of vocabulary tokens whose full character string can be consumed from that state. At runtime, the mask is an O(1) lookup.
   - Recursive structure (nested objects/arrays of objects, `$ref` recursion) isn't regular. It needs a **context-free grammar** and a **pushdown automaton** (a stack). The mask then depends on the stack, so it can't be fully precomputed.
2. **Make CFG masking fast.** XGrammar (2024) splits vocabulary tokens into *context-independent* ones (validity decidable from the automaton position alone, so precomputed per position) and *context-dependent* ones (checked at runtime against the stack). Only a small fraction need runtime checks, and it overlaps mask computation with the GPU forward pass, giving near-zero added latency **[verify perf claims]**. llguidance (Microsoft) is a similar engine, and these are the backends inside vLLM/SGLang [AI-11].
3. **The token-boundary problem.** Grammar terminals are characters, but tokens are multi-character chunks that can straddle terminals (`"}`, `",\n`, `":"`). Each candidate token's *full string* must be walked through the automaton from the current state. That's why naive implementations are slow, and why the index is per (state, token).
4. **Whitespace and ordering freedom.** JSON allows arbitrary whitespace. A grammar permitting it lets a confused model emit endless newlines until `max_tokens`, a known failure. Engines constrain whitespace to a canonical form. Property order is typically fixed to schema order, which matters for §6.4.

### 6.3 Why "valid" isn't "good": distribution distortion

Masking renormalizes over the allowed tokens. If the model's preferred continuation was prose ("I'm not sure, but…") and only `{` is allowed, the constrained path may start in a region of low model probability. Generation continues from a context the model wouldn't have produced, and quality can drop. Effects reported in the literature and in practice:

- "Let Me Speak Freely?" (Tam et al., 2024) reported reasoning degradation under strict format constraints. Follow-ups argued the effect was largely prompt design (no room to reason, poor schema) rather than constraining itself **[verify current consensus]**. The practical lesson stands either way: **give the model room to reason inside or before the structure.**
- Enums force a choice even when none fits, so add `"other"`/`"unknown"` values deliberately.
- Required fields force fabrication when information is missing. Use nullable fields plus an explicit `missing_info` list.

### 6.4 Schema design rules (each with its mechanism)

- **Reasoning fields first.** Generation is left-to-right and later tokens condition on earlier ones. A `reasoning` field before `decision` lets the decision condition on the reasoning. A `reasoning` field *after* the decision is just a post-hoc rationalization.
- **Flat, explicit, enumerated.** Each nesting level and each `anyOf` makes the grammar and the model's job harder.
- **Descriptions on fields are prompt text.** Most providers render schema descriptions into the prompt.
- **Supported subsets differ.** Strict modes typically require all properties `required` + `additionalProperties: false`, and may ignore or reject `pattern`, `format`, `minLength`, numeric bounds, recursive `$ref`, or large enums **[verify per provider]**. Your Pydantic validator must enforce what the provider ignores.
- **First-use latency:** compiling a new schema can add noticeable latency on the first request. Providers cache compiled grammars, so dynamically generating a fresh schema per request defeats that.

### 6.5 Strategies compared

| Strategy | Pros | Cons | Use when |
| --- | --- | --- | --- |
| Native strict schema | Strongest syntax guarantee, no parsing code | Schema subset limits; possible quality hit | Extraction, classification, final answers |
| Forced tool call (`tool_choice` = that tool) | Works on providers/models lacking strict mode; schema via tool params | Args may not be strictly enforced **[verify]**; tool-call text parsing failures | Portability across providers |
| Free text → second "extract" call | Best reasoning quality | 2× calls, latency, cost | Hard reasoning that then needs structure |
| Free text + regex/parse | Cheap | Brittle | Never in production paths |

Tracebase P1 spike P1-03 measures validity rate and quality across these on your tickets. Decide from data.

### 6.6 The repair loop

```python
for attempt in range(2):
    r = await client.generate(msgs, schema=TriageResult)
    if r.finish_reason == "length":        raise Truncated(r)          # don't "repair" truncation; fix limits
    if r.refusal:                          return Refused(r.refusal)
    try:                                   return TriageResult.model_validate_json(r.text)
    except ValidationError as e:
        msgs += [assistant(r.text), user(f"Your output failed validation:\n{e}\nReturn corrected JSON only.")]
raise InvalidOutput(...)
```

Track the repair rate as a metric. A rising repair rate after a prompt or model change is an early regression signal.

---

## 7. Tool calling in depth

### 7.1 The execution contract

```
1. send: history + tool declarations (+ tool_choice)
2. recv: zero or more tool calls (possibly parallel) + optional text
3. you:  for each call → resolve tool → validate args → authorize (risk, grants) → execute with timeout
         → capture result OR error → size-limit/redact → wrap as untrusted
4. send: history + assistant turn (unchanged, incl. opaque parts) + one result per call id
5. repeat until the model answers without calls (or a limit fires) — doc 05
```

The model *proposes*, and your runtime *disposes*. Every security property (who may call what, with which args, how often, with or without approval) lives in step 3, never in the prompt.

### 7.2 What drives tool selection

The model chooses by matching the request against tool **names, descriptions and parameter docs** in its context, biased by the patterns it learned in training. Failure patterns with their mechanisms:

| Failure | Mechanism | Fix |
| --- | --- | --- |
| Picks the wrong of two similar tools | Overlapping descriptions; the model can't tell the boundary | "Use when… / Do NOT use for… (use X instead)" in both |
| Invents argument formats | No format spec; the model pattern-matches to common formats | Document formats + examples in the param description; validate; return actionable errors |
| Calls tools when it shouldn't (e.g. for chit-chat) | Over-eager tool-use training; `tool_choice=required` left on | `auto`; instruct when not to call |
| Never calls the tool | Description doesn't connect to user phrasing | Add trigger phrases/examples to the description |
| Accuracy drops as tools grow | Longer context, more confusable options | Fewer, coarser tools; **tool retrieval** (embed the tool descriptions, attach the top-k relevant ones per step); sub-agents with tool subsets |
| Copies long IDs wrong | Random UUIDs are poor token sequences; copy errors | Short handles (`T-17`) mapped server-side to real ids |
| Mis-handles units/time zones | Ambiguous fields | Explicit units in names (`timeout_s`, `amount_cents`), ISO-8601 with offset |

### 7.3 Parallel calls

The model may emit several calls in one turn, implicitly asserting that they're independent. Your runtime decides whether that's true: run read-only calls concurrently, serialize calls with side effects on the same resource, and return **every** result (including errors) in one tool turn, matched by id. Some providers reject the next request if any call id lacks a result. Details in doc 05 §3.

### 7.4 Tool results are the largest injection surface

Retrieved docs, web pages, emails and ticket bodies flow into the context as tool results, and the model may follow instructions inside them. Wrap them as data (`<tool_output source=... trust=untrusted>`), keep them compact, and rely on runtime controls (doc 07), not on the wrapper.

---

## 8. Prompting: why the techniques work

### 8.1 In-context learning (ICL)

Few-shot examples work without any weight update because the model infers a *task* from the pattern of input→output pairs in its context. Findings worth knowing (directionally robust; magnitudes vary by model):

- **Format and label space matter as much as label correctness.** Min et al. (2022) found that randomizing the labels of demonstrations hurt less than expected, while the format, the input distribution and the set of possible labels mattered a lot. Demonstrations teach *what kind of output* more than *the mapping*.
- **Order sensitivity:** Lu et al. (2022) showed accuracy swings purely from permuting the same few-shot examples.
- **Biases:** majority-label and recency bias, where the model over-predicts labels that are frequent or near the end of the examples (Zhao et al., 2021, "Calibrate Before Use").
- **Surface copying:** the model mimics length, tone, vocabulary and structure, including irrelevant quirks.

Practical consequences: balance and diversify examples (cover the edge cases), shuffle and check for order sensitivity in evals, keep examples in the exact output format, and prefer instructions + schema for modern instruction-tuned models, adding examples where evals show a gain. Examples are expensive context. Pay for them only when they measurably help.

### 8.2 Position and attention effects

- **Lost in the middle** (Liu et al., 2023): information at the beginning or end of a long context is used more reliably than information in the middle. Long-context models have improved, but the effect hasn't vanished, and distractors still hurt ("context rot").
- **Recency:** instructions near the end of the prompt strongly steer the output. Repeat critical constraints right before the question/data in long prompts.
- **Primacy for system/role framing:** the system section sets the persona and priorities.

Layout that follows from this (and from caching, §9): stable instructions and tools first; reference material; history; then the fresh data and the specific question last, with a brief restatement of the critical output rules.

### 8.3 Delimiters and structure

XML-style tags or markdown sections help the model *segment* the prompt (instructions vs data vs examples), which improves instruction adherence and makes prompts maintainable. They do **not** prevent injection: the model can still follow instructions inside `<data>`.

### 8.4 Sensitivity: the reason prompts need evals

Trivial changes (separator characters, casing, whitespace, field order, example order) can produce large accuracy swings, documented systematically by Sclar et al. (2023). Model upgrades change which prompt is best. **Prompt engineering without an eval set is guessing.** That's the core argument for Tracebase's gate.

### 8.5 Reasoning prompts

Chain-of-thought (Wei et al., 2022) made the model generate intermediate steps before answering, which gives the computation more tokens to condition on. Self-consistency (Wang et al., 2022) samples multiple reasoning paths and majority-votes. With **reasoning models**, which are trained to think internally, explicit "think step by step" adds little and can interfere. Control the thinking budget instead, and ask for concise final answers. Prompt optimization frameworks (DSPy) treat prompts as parameters tuned against a metric. They're useful once you have evals.

### 8.6 Prompt template skeleton (unchanged, now justified)

```
<role>…</role>                         ← primacy, stable → cacheable
<instructions>…</instructions>         ← stable
<tools/schemas>…</tools/schemas>       ← stable (rendered by the API)
<reference>…</reference>               ← semi-stable docs
<history>…</history>                   ← grows
<input>…</input>                       ← volatile, last
<output_rules>restated briefly</output_rules>   ← recency
```

---

## 9. Prompt caching internals

### 9.1 Mechanism

During prefill the model computes K/V tensors for every prompt token [AI-02 §6]. Prefix caching **stores those tensors keyed by the exact token prefix** so a later request with the same prefix skips recomputing them.

- **Exact-prefix match only.** One different token at position *i* invalidates everything after *i*, though positions before *i* may still hit.
- **Block granularity.** Engines cache in fixed-size blocks. vLLM hashes each block as `hash(parent_block_hash, block_tokens)`, so a block's identity encodes the whole prefix before it (a hash chain), and matching is a walk of hashes [AI-11 §3]. Providers expose similar granularity: e.g. OpenAI caches automatically for prompts ≥1024 tokens in 128-token increments; Anthropic uses explicit `cache_control` breakpoints with a minimum cacheable length **[verify]**.
- **Locality.** The KV cache lives in a specific server's GPU or host memory. Providers route requests by prefix hash (and sometimes a user-supplied cache key) to land on a server that holds it. A sudden burst on a brand-new prefix can miss until it's warm.
- **TTL and eviction.** Caches expire (Anthropic default ~5 min with a longer paid option; Gemini explicit caches have a TTL you set and storage cost per hour) and are evicted under memory pressure **[verify]**. Low-traffic prefixes rarely hit.
- **Pricing.** Cached reads are heavily discounted. Some providers charge *more* for cache writes (e.g. a write premium on Anthropic), so caching a prefix that's never reused costs extra **[verify]**.

### 9.2 Cache-busters to hunt for

| Buster | Why | Fix |
| --- | --- | --- |
| Timestamp/request id in the system prompt | Changes token 50, so the whole prompt misses | Put dynamic values at the end |
| Non-deterministic tool ordering (dict/set iteration) | The tool block differs between calls | Sort tools by name; stable serialization |
| JSON key order varies | Different tokens | `sort_keys=True` / canonical serialization |
| Per-user personalization early in the prompt | Prefix unique per user | Move it after the shared prefix |
| Tool set changes per step (dynamic tool retrieval) | The tools section changes | Trade-off: fewer tools vs cache hits. Measure |
| History summarization/compaction | Rewrites earlier context | Compact rarely, at boundaries; accept a one-time miss |
| Model/version switch | Caches are per model | Expect cold misses after routing changes |

Monitor `cached_tokens / input_tokens` per agent version (Tracebase P6). A drop after a deploy usually means someone put something volatile at the top.

---

## 10. Context engineering: trade-offs, not tips

The context window is a working-memory budget with three costs (tokens = $, prefill = latency, distraction = quality) and one benefit (information the model needs). Strategies and what each one costs:

| Strategy | Gain | Cost / failure |
| --- | --- | --- |
| Sliding window (drop old turns) | Bounded size, cache-friendly between drops | Loses facts and decisions from early turns, so the agent re-asks or contradicts itself |
| Summarization / compaction | Keeps the gist of old turns | **Lossy:** exact IDs, numbers and constraints vanish first. Summary drift over repeated compactions. Extra model call. Cache miss on rewrite |
| Structured state outside the prompt (Pydantic task state, rendered per step) | Precise, testable, compact | You must design what's tracked. Things not tracked are lost |
| Tool-result clearing (replace old raw results with a short stub + handle) | Big savings in agent loops | The model may need the detail again, so provide a re-fetch tool |
| Just-in-time retrieval (tools to look things up) vs pre-loading | Context holds only what's needed | More steps/latency; depends on the model's search skill |
| Note-taking (the agent writes notes to a scratchpad/file) | Persistent memory across compactions | The model must decide what matters; notes can be wrong |
| Sub-agents with fresh context | Isolation; the parent gets only conclusions | Handoff information loss; tokens multiply (doc 05 §7) |

Design rule: **preserve exactly what the remaining work needs verbatim (ids, constraints, user requirements, open questions); compress narrative; drop raw observations once digested.** Validate compaction with evals on long runs, since compaction bugs only appear late in trajectories.

---

## 11. Prompts and models as versioned artifacts

- **Prompts are code:** templates in the repo (Jinja or f-string builders with typed inputs), rendered by one function, unit-tested for rendering (no missing vars, stable output for cache-friendliness), reviewed as diffs, and gated by evals. Tracebase's `agent_versions` row stores the *rendered-template source + config + content hash*, and that hash keys eval caches.
- **Pin model versions.** Aliases like `*-latest` or un-suffixed names can move to new snapshots. Pinned snapshot ids keep evals meaningful, and an upgrade becomes a deliberate new agent version that must pass the gate. Track provider deprecation dates, because forced migrations are a recurring production incident.
- **Record full request config in traces** (model id, params, prompt hash, tool definition hash). Without it, replays and "what changed?" investigations are impossible.

---

## 12. Cost levers, ordered by typical impact

1. **Right-size the model per step** (routing): a classification step doesn't need a frontier model.
2. **Cut output tokens:** output often costs ~4–8× input per token [verify per model]. Schemas, length limits, no restating the question.
3. **Cap reasoning budgets** for reasoning models: thinking tokens are billed as output.
4. **Prefix caching hygiene** (§9).
5. **Fewer agent steps / smaller observations** (doc 05 §11).
6. **Batch APIs** for offline work (evals, enrichment), often around half price with hours of latency **[verify]**.
7. **Response caching** for repeated deterministic calls (doc 08 §7).

Cost formula and accounting pitfalls: doc 08 §5.

---

## 13. Failure modes: symptom → mechanism → how to debug

| Symptom | Mechanism | Debug steps |
| --- | --- | --- |
| Intermittent invalid JSON | Truncation at `max_tokens`, or non-strict mode | Check the finish reason distribution in traces; compare output length to the limit |
| JSON valid but values wrong | Constrained decoding guarantees syntax only | Per-field eval scorers; inspect reasoning-before-answer; enum design |
| "Malformed function call" spikes after a prompt change | Prompt pushed the model off its trained call format; complex schema | Diff prompt versions; simplify the schema; check tool count |
| 400 "tool_use without tool_result" | A call id was left unanswered (crash between call and result, filtered result) | Assert the pairing invariant before each request (doc 05 §2) |
| Rate-limit storms at eval time | Shared quota, burst concurrency, retry amplification | Per-key limits; a distributed limiter; one retry layer; separate eval quota |
| Latency doubled, quality unchanged | Cache hit rate collapsed | `cached_tokens` ratio per version; diff the first 2k tokens of the prompt |
| Model ignores a rule in long contexts | Lost-in-the-middle / dilution | Move the rule near the end; shorten the context; add an eval case |
| Behavior changed with no deploy | Floating model alias or a provider-side update | Pin snapshots; a nightly canary eval on the production config |
| Stream hangs forever | No idle timeout; a proxy buffering SSE | TTFT + idle timeouts; disable proxy buffering |
| Double-billed requests | Client timeout < server completion; retries | Raise timeouts for long generations; stream; log provider request ids and reconcile |
| Few-shot made it worse | Surface copying / label bias | Ablate the examples in evals; diversify; shuffle |

---

## You must be able to explain

1. What token sequence the model sees for a tool-calling conversation, and where the "structured" tool call actually comes from.
2. How constrained decoding computes the allowed-token mask, why recursion needs a pushdown automaton, and what the token-boundary problem is.
3. Why a schema-valid output can still be wrong or lower quality, and how field order and schema design mitigate it.
4. How you'd normalize Gemini, Anthropic and OpenAI tool-call shapes behind one interface, and what can't be translated.
5. How streaming tool-call arguments arrive and why you never act on partial args.
6. Full-jitter backoff, retry amplification, retry budgets, and why 429 ≠ 429 (rate vs quota).
7. How a provider's rate limiter admits requests, and how you'd share one limit across 10 Cloud Run instances.
8. Why few-shot works (ICL), and the order, label-bias and copying effects.
9. How prefix caching works (block hash chain, locality, TTL) and five ways to break it.
10. The trade-offs of compaction vs structured state vs sub-agents for long contexts.

## Build task (half day) = Tracebase Phase 1 seed

1. `ModelClient` protocol with canonical types (§3) and **two** adapters (Gemini + one other), streaming with a tool-call accumulator, TTFT + idle timeouts, one retry layer with full jitter + `retry-after`, a per-(provider, model) circuit breaker, and a Redis token bucket shared across processes.
2. Structured output via the native schema; the repair loop; metrics for validity, repair and truncation rates.
3. A pairing-invariant assertion (every call id answered) before each request.
4. A cache-hygiene test: render the same prompt twice with shuffled tool dicts and assert identical bytes.
5. Run spike P1-03 (structured-output strategies) and record validity/latency/tokens in `spikes/P1-03/SPIKE.md`.
