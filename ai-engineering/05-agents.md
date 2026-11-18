# 05 · Agents — Loop Internals, Planning, Multi-Agent, Durable Execution

Tracebase's core. The agent loop fits in 20 lines; everything hard about agents is what surrounds it: state shapes and invariants, stop conditions, parallel side effects, planning strategies, delegation, crash recovery without double side effects, memory, sandboxing, and cost growth. Most of it is distributed-systems engineering, which is your home turf.

Tracebase mapping: §1–§4 → Phase 1; §5–§7 → Phase 3; §8 → Phase 1 + Phase 7 (approvals); §9 → Phase 8 (ADK adapter); §11 → Phase 6; §12 → Phase 8.

---

## 1. Definition and the minimal loop

**Agent = a model in a loop that chooses the next action (call tools, or finish) based on everything observed so far, under limits enforced by a runtime.**

```python
async def run_agent(model, tools, system, task, limits) -> Final:
    state = RunState(messages=[user(task)], step=0, spent=Budget())
    while True:
        check_limits(state, limits)                      # steps, tokens, $, wall clock, loop detection
        resp = await model.generate(system=system, messages=state.messages, tools=tools.schemas())
        state.messages.append(resp.message)              # assistant turn, verbatim (incl. opaque parts)
        state.spent += resp.usage
        if not resp.tool_calls:
            return finalize(resp)                        # validate final output (schema / finish tool)
        results = await execute_all(tools, resp.tool_calls, state)   # §3 semantics
        state.messages.append(tool_turn(results))        # one result per call id
        state.step += 1
        await checkpoint(state)                          # §8
```

Frameworks (LangGraph, ADK, OpenAI Agents SDK, Pydantic AI, CrewAI) are this loop plus state persistence, tracing, delegation and interrupts. You write it first (Tracebase P1) so that every framework afterwards reads as "oh, that's their version of X."

---

## 2. Message state: shapes and invariants

The history is a list of typed messages (doc 03 §3 canonical types). Invariants the runtime must uphold, since providers reject or misbehave otherwise:

1. **Call/result pairing:** every `ToolCallPart.id` in an assistant turn is answered by exactly one `ToolResultPart.call_id` in the immediately following tool turn, before the next model call. Violations come from crashes between call and result, filtered or blocked tools, or partial parallel failures. *Always* synthesize a result (`is_error=True, "cancelled: run resumed after crash"`) rather than dropping it.
2. **Assistant turns are immutable:** store them exactly as returned, including thinking/opaque parts. Editing them (e.g. "fixing" bad args) desynchronizes what the model believes it said from what it sees, and can break provider signature checks.
3. **Role alternation** where providers require it (user/assistant alternation in some APIs): merge adjacent same-role turns in the adapter, not in your state.
4. **The system prompt is not history:** keep it separate, versioned, and static for caching.

Beyond messages, keep **structured run state** that the model doesn't own:

```python
class RunState(BaseModel):
    run_id: str; agent_version_id: str; step: int
    messages: list[Msg]
    plan: list[PlanItem] | None          # if a planner exists (§5)
    facts: dict[str, Any]                # extracted values the runtime trusts (validated)
    pending_approval: ApprovalRef | None
    spent: Budget                        # tokens in/out/thinking, $, wall time
    tool_call_counts: dict[str, int]     # for loop detection / per-tool caps
```

Why separate it: the runtime makes decisions (limits, approvals, resume) from typed state, never by parsing prose out of the transcript.

### Stop conditions, and why "no tool calls" isn't always enough

| Stop | Mechanism | Risk |
| --- | --- | --- |
| Natural: the model replies without tool calls | Default in most APIs | Premature stop: the model "answers" before finishing work |
| **Explicit `finish(result: Schema)` tool** | The model must call a tool whose args are the final structured result | Clean structured output; lets you require `finish` via `tool_choice=ANY` on the last allowed step |
| Step / token / $ / wall-clock limit | Runtime | Partial work. Return a *structured failure* with the progress so far, not an exception string |
| Loop detection | Same (tool, args-hash) N times, or no new information over K steps | False positives on legitimate polling. Allow-list polling tools |
| Human interrupt / approval wait | Runtime pauses (§8.6) | State must be durable while paused |
| Verifier gate | A check (tests, schema, critic) must pass before accepting `finish` | Extra cost; can loop. Cap retries |

Tracebase: use `finish` with `TriageResult` as its schema, force it on the final allowed step, and record *which* stop condition fired as a span attribute. That distribution is a key health metric.

---

## 3. Parallel tool calls: execution semantics

When a model emits N calls in one turn, it's claiming they're independent. Your runtime must decide whether that's true:

- **Classify per tool:** `read_only`, `idempotent_write`, `non_idempotent_write`, `external_effect` (email/payment). Run reads concurrently; serialize writes on the same resource (key by resource id); route external effects through approval/policy first.
- **Partial failure:** gather with `return_exceptions=True`-style semantics. One failure must not cancel successful siblings' results, and every call gets a result (pairing invariant). Use `TaskGroup` only where sibling cancellation is actually what you want.
- **Ordering:** return results in the call order (by id). Don't rely on completion order.
- **Concurrency caps:** per tool and per downstream system (rate limits), in addition to the global model-call limiter.
- **Timeouts per call**, with the run's deadline as the ceiling. A timed-out *write* has an unknown outcome. Record it as `unknown` and reconcile via idempotency keys (§8.3), not by blind retry.
- **Conflicting calls** (e.g. `update_ticket(status=closed)` and `update_ticket(status=escalated)` in one turn): detect same-resource conflicts and reject both with an error explaining the conflict. Let the model choose.

---

## 4. Workflows vs agents: the autonomy dial

| | Workflow (code decides flow) | Agent (model decides flow) |
| --- | --- | --- |
| Predictability, testability | High: unit-test each edge | Low: needs evals over trajectories |
| Cost/latency | Bounded, known | Variable; heavy tail |
| Handles novel situations | Poorly | Well |
| Failure blast radius | Contained per step | Can wander |

Patterns from Anthropic's "Building effective agents" (Dec 2024), with the trade-off of each:

1. **Prompt chaining:** sequential focused calls with programmatic gates between them. Each step is easy to evaluate, but latency adds up.
2. **Routing:** classify, then dispatch to a specialized prompt/model. Big cost lever, but misroutes are silent unless measured.
3. **Parallelization:** *sectioning* (independent subtasks) or *voting* (N samples → aggregate). Better quality and lower latency per section, at N× cost.
4. **Orchestrator–workers:** a model decomposes dynamically and delegates (§7).
5. **Evaluator–optimizer:** generate → critique → revise (§6). Works only with a meaningful evaluator.

Rule: **use the least autonomy that passes your evals.** In real systems, an agentic step is usually embedded inside a workflow (Tracebase's triage: a fixed outer pipeline of classify → diagnose → resolve → verify, with agentic diagnosis).

---

## 5. Reasoning and planning strategies

### 5.1 ReAct: where it came from and why it works

**ReAct** (Yao et al., 2022; ICLR 2023) interleaves *Thought* (free-text reasoning), *Action* (tool call) and *Observation* (tool result). The paper compared it on knowledge tasks (HotpotQA, FEVER, with a Wikipedia search API) and interactive tasks (ALFWorld, WebShop) against:

- **CoT-only** (reason without tools): fluent, but facts are hallucinated and errors propagate through the chain because nothing external corrects them.
- **Act-only** (tools without reasoning): grounded, but poor at decomposing goals, tracking progress and recovering from errors.

ReAct grounds each reasoning step in real observations and uses reasoning to choose and sequence actions. Notable failure modes from the paper still seen today: **repetitive loops** (re-issuing the same search), and **distraction by uninformative observations** (a bad search result derails the plan). The paper also found combining ReAct with CoT self-consistency (falling back between them) did best on some tasks.

Modern native tool calling *is* ReAct internalized: reasoning (visible text or hidden thinking) precedes calls, and observations come back as tool results. You don't format "Thought:/Action:" strings anymore, but the dynamics and failure modes are identical.

### 5.2 Plan-then-execute variants

| Pattern | Mechanism | Pros | Cons |
| --- | --- | --- | --- |
| **ReAct** | Decide one step at a time | Adaptive | Many model calls; history grows each step (§11); myopic |
| **Plan-and-Execute** | A planner writes a step list; an executor (cheaper model or ReAct sub-loop) does each step; replan on failure or new information | Fewer big-model calls; a plan is inspectable; good for long tasks | Plans go stale; replanning logic is extra machinery |
| **ReWOO** (Xu et al., 2023) | The planner emits the full plan *with variable placeholders* (`#E1 = search(...)`, `#E2 = lookup(#E1)`); workers execute tools without model calls in between; a solver composes the answer | Large token savings (observations aren't fed back into repeated planner calls); robust to tool failure | Brittle when later steps depend on *content* of earlier results in unforeseen ways |
| **LLMCompiler** (Kim et al., 2023) | The planner emits a DAG of tool calls; an executor runs independent nodes in parallel | Latency wins via parallelism | Needs accurate dependency planning |
| **Tree of Thoughts** (Yao et al., 2023) / **LATS** (Zhou et al., 2023) | Explore multiple branches; evaluate states (LATS: Monte-Carlo tree search + reflection + value estimates) | Higher success on hard search/reasoning problems | Many× cost; needs a state evaluator and often an environment that can be reset; rarely worth it in production request paths |

Engineering takeaway: planning patterns trade **adaptivity** against **cost/latency/predictability**. Persist the plan in `RunState.plan` (not just in prose) so the runtime, UI and evals can see progress, and so a resumed run continues the same plan.

### 5.3 Reflection and self-correction: when it helps

- **Reflexion** (Shinn et al., 2023): after a *failed trial* (signaled by an external evaluator: unit tests, environment reward), the agent writes a verbal reflection stored in episodic memory, and the next trial conditions on it. "Verbal reinforcement learning," with no weight updates. Gains came on tasks with a clear success signal (coding with tests, ALFWorld).
- **Self-Refine** (Madaan et al., 2023): the same model generates → critiques → refines. It helps on open-ended quality (style, constraint satisfaction).
- **The counterpoint** (Huang et al., 2023, "Large Language Models Cannot Self-Correct Reasoning Yet"): *intrinsic* self-correction (no external feedback) on reasoning tasks often doesn't help and can flip correct answers to wrong ones.

**Rule:** reflection pays off when the critic has information the generator didn't: test results, schema validation, retrieved evidence, a rubric checking verifiable properties (citations exist, the action is permitted), or a stronger/different model. Measure it (Tracebase P3-02): reflection is a cost multiplier that must earn its place, per task type.

---

## 6. Tool design = agent interface design

SWE-agent (Yang et al., 2024) coined the **agent-computer interface (ACI)**: the same model performed markedly better on software tasks when given tools designed *for an LM* (concise outputs, guarded edits with immediate lint feedback, search tools with capped result counts) than with raw shell access. Tool design is the highest-leverage, lowest-cost lever you have.

Principles, each with the failure it prevents:

| Principle | Failure without it |
| --- | --- |
| **Few, task-level tools** (`get_customer_summary`) over thin API wrappers (`GET /customers`, `GET /orders`, …) | Long call chains, more chances to err, context bloat |
| **Compact, ranked, paginated outputs** with counts ("showing 10 of 2,314; refine query") | A 50 KB JSON dump floods the context; the model fixates on irrelevant fields |
| **Actionable errors** ("`order_id` must match `[A-Z]\d+`; got `17`. Did you mean `A17`?") | Generic 500s → the model retries blindly or gives up |
| **Short server-side handles** instead of long opaque ids | Copy errors on UUIDs, so the wrong resource is acted on |
| **Explicit units, time zones, enums** in names and schemas | Silent unit bugs (seconds vs ms, local vs UTC) |
| **Idempotency keys** generated by the runtime, never by the model | Duplicate side effects on retries/resume (§8) |
| **Risk metadata** enforced by the runtime | The model "decides" a deletion is fine |
| **Guardrails inside tools** (dry-run modes, confirmation fields, row limits) | Excessive agency [AI-07] |
| **Stateless where possible**; stateful tools expose explicit state (`session_id`) | Hidden state diverges after a resume |
| **Consistent naming** (`verb_noun`, namespaced `conduit.search_documents`) | Tool confusion across servers |

Evaluate tools directly: trajectory scorers for "right tool / valid args" (doc 06) and the rate of tool errors per tool. A tool with a high error rate is a design bug, not a model bug.

---

## 7. Multi-agent systems

### 7.1 What a "sub-agent" really is

A sub-agent is another loop with its own system prompt, tools, model and, crucially, **its own context window**. Delegation is a tool call (`delegate(worker, task, context)`) whose execution runs a child loop and returns its final output as the tool result. Hierarchical delegation = agents as tools. Handoffs (OpenAI Agents SDK/Swarm style) are a variant: a tool that *transfers control*, so the conversation continues with a different agent's prompt and tools instead of returning to the caller.

### 7.2 The real trade-off: context isolation vs context loss

| Benefit | Mechanism |
| --- | --- |
| Context isolation | The child burns 30k tokens exploring and returns 500 tokens of conclusions; the parent's context stays clean (fights context rot and quadratic growth, §11) |
| Specialization | Small prompts and tool sets per role → better selection accuracy, separately evaluable |
| Parallelism | Independent sub-tasks (research breadth) run concurrently → lower wall-clock time |

| Cost | Mechanism |
| --- | --- |
| Token multiplication | Each child re-reads its own system prompt and tools and does its own exploration. Anthropic reported its multi-agent research system used far more tokens than single-agent chat (roughly an order of magnitude) **[verify figures]** |
| Handoff information loss | The child sees only the task string the parent wrote, not the parent's accumulated context and implicit decisions |
| Conflicting decisions | Parallel children make incompatible assumptions (Cognition's "Don't Build Multi-Agents" essay, 2025: "actions carry implicit decisions") |
| Debuggability | Failures span agents, which is why Tracebase's span tree exists |

Decision rule: multi-agent wins for **breadth-first, separable, read-heavy** work (research, parallel diagnosis of independent subsystems). It loses for **tightly coupled, write-heavy** work (editing one codebase, a single customer transaction), where one agent with good tools and context management is more reliable.

### 7.3 How multi-agent systems fail

The MAST taxonomy (Cemri et al., 2025, "Why Do Multi-Agent LLM Systems Fail?") annotated traces from several open multi-agent frameworks and grouped failures into three families **[verify exact counts/names]**:

1. **Specification and system design:** agents disobey their role or task spec, step repetition, loss of conversation history, unaware of termination conditions.
2. **Inter-agent misalignment:** a sub-agent fails to ask for clarification, task derailment, information withholding, ignoring other agents' input, reasoning–action mismatch.
3. **Task verification and termination:** premature termination, no or incomplete verification, incorrect verification.

Their headline lesson: many failures are *system design* problems (unclear roles, missing verification, bad termination logic), not model capability problems, so better orchestration and verification design fixes them. Map each family to a Tracebase mechanism: role specs as versioned prompts, validated handoff schemas, an explicit `finish` contract, verifier/critic steps, and trajectory evals.

### 7.4 Making delegation robust

- **Structured handoff contracts:** `delegate` args include the objective, constraints, the relevant facts (from `RunState.facts`), the output schema, and a budget. The child returns a schema-validated result + confidence + open issues.
- **Budget slicing:** the child gets a fraction of the parent's remaining $, steps and time.
- **Depth limit** (e.g. 2) to prevent recursive delegation explosions.
- **Shared read-only facts vs private scratch:** the parent owns the truth; children propose updates, and the parent validates and merges them.
- Agent-to-agent protocols across organizations exist (Google's A2A protocol) **[verify status]**. Within one runtime, plain function calls with schemas are simpler.

---

## 8. Durable execution: state, crashes and side effects

An agent run is a long-running, multi-step process with external side effects, executed on machines that crash, get redeployed, or lose their network. This is a classic distributed-systems problem. The theory:

### 8.1 Two ways to persist progress

| | Snapshot checkpoints | Event sourcing + deterministic replay |
| --- | --- | --- |
| What's stored | Full `RunState` after each step | An append-only log of events (model responses, tool results, timers, signals) |
| Recovery | Load the latest snapshot, continue | Re-run the orchestration code from the start, feeding recorded results instead of re-executing them, until the log ends; then continue live |
| Requirements | State fully serializable | **Orchestration code must be deterministic**: all non-determinism (LLM calls, tools, time, randomness) must go through recorded "activities" |
| Code changes mid-run | Easy-ish (state schema migrations) | Hard: changed code can diverge from history (Temporal calls these non-determinism errors; it needs explicit versioning/patching APIs) |
| Audit/debug | Point-in-time states | Complete history, time travel |
| Examples | LangGraph checkpointer (per super-step), Tracebase `checkpoints` table | Temporal, Restate, DBOS-style durable functions **[verify product details]** |

LLM agents fit the event-sourced model naturally: every model call and tool call *is* an activity whose result gets recorded, which is also exactly what Tracebase spans record. That's why Tracebase replay with recorded tools (P2) and crash recovery (P1) are two views of the same design. Tracebase uses snapshots per step (simple, and adequate because the loop is the only orchestration code). Mention event sourcing as the generalization in interviews.

### 8.2 The exactly-once illusion

End-to-end exactly-once execution of external side effects is impossible in the presence of crashes. Consider:

```
worker: call payment API ──► API charges card ──► response lost / worker crashes before recording
recovery: was it charged?  The worker can't know from local state alone.
```

Your options form the standard menu:

1. **At-least-once + idempotency = effectively-once.** Generate a deterministic `idempotency_key = hash(run_id, step, call_index)` *before* executing, and pass it to the downstream system (Stripe-style `Idempotency-Key` headers), which dedupes. Store the result keyed by it (`tool_executions` table). On re-execution you get the stored or deduped result.
2. **Check-then-act reconciliation** when the downstream lacks idempotency: before retrying an `unknown`-outcome write, query the system ("does ticket T-17 already have note N?").
3. **At-most-once** for effects where a duplicate is worse than an omission: don't retry; surface `unknown` to a human.

Rule for Tracebase/Conduit: every write tool must declare which of these it uses. "Retries are safe" must be a property the tool proves, not one the runtime assumes.

### 8.3 Leases, heartbeats, fencing

A worker claims a run with a **lease** (`lease_until = now + 30s`) and renews it with heartbeats. If it dies, the lease expires and another worker claims the run. The classic bug: a worker that was merely *paused* (a GC pause, network partition, CPU throttling on Cloud Run) wakes up after its lease expired and keeps writing, so two workers now advance the same run.

Fix: **fencing tokens** (as described by Martin Kleppmann). Every claim increments `runs.lease_version`, and every state write is conditional: `UPDATE runs SET … WHERE id=$1 AND lease_version=$2`. A zombie's writes match zero rows, and it must abort. Apply the same token to checkpoint inserts and tool-execution records.

### 8.4 Sagas: multi-step side effects

If step 2 (charge card) succeeds and step 4 (create shipment) fails permanently, you need **compensation** (refund) rather than rollback, since there's no distributed transaction. A saga = a sequence of local actions, each with a compensating action, executed in reverse on failure. For agents:

- Give write tools an optional `compensate` counterpart (`close_ticket` ↔ `reopen_ticket`).
- Some effects aren't compensable (an email sent, a password reset seen by a user). Order plans so irreversible actions come **last**, after all verification, and behind approval.
- Record compensations as spans so the trace shows the unwind.

### 8.5 Versioning in-flight runs

A run is pinned to its `agent_version_id` for its lifetime. Deploying v3 doesn't change runs that started on v2. Code changes to the *runtime itself* (the loop, tool implementations) must stay compatible with persisted state (schema version on `RunState`, upgrade functions), or the run must be drained before the deploy. This is the agent analogue of database migration discipline.

### 8.6 Pause/resume (human-in-the-loop) semantics

- Pausing must **release the worker** (status `WAITING_APPROVAL`, job completed) rather than blocking a process for hours.
- On resume, the runtime re-enters from the checkpoint. **Gotcha:** frameworks that resume by *re-running the interrupted step from its start* (LangGraph re-executes the node containing `interrupt()` on resume **[verify]**) will repeat any side effect performed earlier in that step. Put side effects after the approval point, or make them idempotent.
- Approval decisions must bind to the *exact* args shown to the human (store the args server-side and execute those, not args re-supplied later).
- Expiry is a decision: an expired approval resolves as `rejected`, and the agent is told so.

---

## 9. Framework internals: what they actually implement

### 9.1 LangGraph

- **StateGraph:** you declare a typed state schema; **nodes** are functions `state → partial update`; **edges** (static or conditional) choose the next node(s).
- **Channels and reducers:** each state key is a channel with a reducer that merges updates. The default reducer overwrites. `messages` typically uses an `add_messages` reducer that appends and merges by message id. Two parallel nodes writing the same overwrite-channel in one step is an error (`InvalidUpdateError`) **[verify]**, which forces you to declare merge semantics for concurrency.
- **Execution model (Pregel / bulk-synchronous parallel):** execution proceeds in **super-steps**. All nodes triggered in a super-step run (in parallel); their updates are applied at a barrier via the reducers; the resulting state determines which nodes run next. `Send` enables dynamic map-reduce fan-out.
- **Checkpointer:** after each super-step, state is persisted keyed by `thread_id` (+ checkpoint id) to memory, SQLite or Postgres. That enables resume, **time travel** (inspect or fork from any prior checkpoint), and multi-turn conversations.
- **Interrupts:** static (`interrupt_before/after` named nodes) or dynamic (`interrupt(value)` inside a node); resume by invoking with a resume command carrying the human's input **[verify API]**.

Mental mapping to Tracebase: node = step; reducer = how you merge worker results; checkpoint per super-step = your per-step checkpoint; interrupt = `WAITING_APPROVAL`.

### 9.2 Google ADK (concepts) **[verify all names against current docs]**

- **Agents:** `LlmAgent`/`Agent` (model + instruction + tools + `sub_agents`); **workflow agents** (`SequentialAgent`, `ParallelAgent`, `LoopAgent`) for deterministic orchestration. Delegation happens via LLM-driven transfer to sub-agents, or by wrapping an agent as a tool (`AgentTool`).
- **Tools:** Python functions (schemas from type hints/docstrings), built-in tools, OpenAPI tools, **MCP toolsets** (it can mount Conduit), agent-as-tool.
- **Runtime:** `Runner` executes an agent against a `Session` (event history + state) from a `SessionService` (in-memory, database, Vertex-managed). State keys can be scoped by prefix (session/user/app/temp).
- **Callbacks:** before/after agent, model and tool. That's the integration point for Tracebase spans, policy checks and caching.
- **Evaluation:** test/eval files with expected tool trajectories and responses; a dev UI; deployment to Vertex AI Agent Engine or Cloud Run.

Tracebase P8 adapter: run an ADK agent inside your worker, translate its event stream and callbacks into spans, and wrap its tool calls with your idempotency and approval layer.

### 9.3 Choosing (or not choosing) a framework

| Need | Own loop | LangGraph | ADK |
| --- | --- | --- | --- |
| Full control, minimal deps | ✓ | | |
| Complex graphs with parallel branches and typed merges | | ✓ | ~ |
| Durable checkpoints + HITL out of the box | build it | ✓ | ✓ (sessions) |
| GCP-native deploy + Gemini features | | | ✓ |
| Interview defensibility | ✓✓ | ✓ | ✓ |

---

## 10. Memory architectures

| Type | Holds | Store | Retrieval |
| --- | --- | --- | --- |
| Working | The current task context | The prompt | — |
| Episodic | What happened in past runs (trajectories, outcomes, reflections) | Rows + embeddings | Similar-task lookup at run start |
| Semantic | Facts and preferences ("user prefers Slack", "VPN host is X") | Key-value / documents + embeddings | By entity + relevance |
| Procedural | How to do things (prompts, playbooks, learned rules) | Versioned prompts/skills | Loaded by role/task |

Mechanics and trade-offs:

- **Write policy** is the hard part. Options: an explicit `remember(fact)` tool (precise, but the model under-uses or over-uses it), or post-run **extraction** (an LLM proposes memory operations; systems like Mem0 frame these as add/update/delete against existing memories to avoid duplicates and contradictions **[verify]**). MemGPT/Letta treats memory as OS-style paging, with the agent editing its own core memory **[verify]**.
- **Read scoring:** Generative Agents (Park et al., 2023) ranked memories by recency + importance + relevance. That's a useful default formula.
- **Conflicts and staleness:** memories need timestamps, sources and supersession (a new fact retires the old one). Otherwise the agent confidently uses outdated facts.
- **Poisoning:** memory is RAG with write access. A prompt injection that gets *written* to memory persists across sessions and users (persistent injection has been demonstrated against production assistants' memory features **[verify incident details]**). Mitigations: per-user/tenant scoping, provenance, no memory writes from runs that processed untrusted content without review, and memory content treated as untrusted on read.
- **Privacy:** deletion requests and retention apply to memory stores.

Tracebase scope: episodic memory = saved runs and eval cases. Skip long-term semantic memory unless evals show a need (and say so; scoping is a skill).

---

## 11. Cost and latency math of loops

Let S = static prefix tokens (system + tools), a = average tokens added per step (assistant turn + tool results), N = steps. The input at step *i* ≈ S + i·a, so:

```
total input tokens ≈ N·S + a·N(N−1)/2        → O(N²) growth in N
```

Implications:

- Doubling the steps roughly quadruples the history cost once a·N dominates S.
- Large tool outputs inflate *a* for every later step. Trimming one 5k-token result early saves 5k × (remaining steps).
- **Prefix caching** discounts the repeated part (everything up to the newest turn is an unchanged prefix *if you never rewrite history*). That's an argument against frequent compaction (doc 03 §9–10).
- **Latency** is sequential: Σ over steps (queue + TTFT + output_tokens × TPOT + tool time). Reasoning models add thinking time per step. Levers: fewer steps (better tools, plan-and-execute), parallel tool calls, a fast model for routine steps, streaming the final answer.
- **Sub-agents** move the exploration tokens to children (the parent's growth slows) but add each child's own S.

Track per run: steps, Σinput, Σoutput, cached ratio and stop reason (Tracebase P2/P6). A rising steps-per-run after a version change is a regression even when accuracy holds.

---

## 12. Sandboxing agent-executed code

When agents run code (data analysis, tests, shell), assume the code is hostile: the model may be manipulated by injected content, or simply be wrong (`rm -rf`, fork bombs, exfiltration via network).

| Isolation | Mechanism | Strength | Cost / notes |
| --- | --- | --- | --- |
| Plain container (Docker/runc) | Linux namespaces + cgroups + seccomp; **shared host kernel** | Weakest for hostile code: kernel exploits escape | Fast, familiar; acceptable only with strict seccomp/no network for semi-trusted code |
| **gVisor** (runsc) | User-space kernel intercepts syscalls; the app never talks to the host kernel directly | Strong reduction of kernel attack surface | Overhead on syscall-heavy and IO workloads; some syscalls unsupported. Google uses it in several products (e.g. App Engine standard, Cloud Run's first-gen environment) **[verify]** |
| **Firecracker microVM** | Minimal KVM-based VMM; each sandbox has its own guest kernel | VM-level isolation | Very fast boot for a VM (~100s of ms); powers AWS Lambda/Fargate; used by code-sandbox products such as E2B **[verify]** |
| Kata Containers | Containers inside lightweight VMs (OCI-compatible) | VM-level | Integrates with Kubernetes runtime classes |
| WebAssembly (e.g. Pyodide) | Language VM sandbox | Strong, capability-based | Limited libraries/syscalls; good for pure computation |

Controls that matter regardless of the layer: **no network by default** (or an egress allowlist), **no credentials** in the sandbox, CPU/memory/pids/disk limits, wall-clock timeout, read-only base image + ephemeral scratch, output size caps, and per-run fresh sandboxes (no state shared between tenants). Your GigaCode/Dreamer experience with containers and Fargate maps directly. The interview point is *why* a shared kernel is the line between "semi-trusted" and "hostile."

---

## 13. Evaluating agents (bridge to doc 06)

- **Outcome:** the end state is correct (DB row, ticket status, answer facts).
- **Trajectory:** required tools called, forbidden tools not called, valid args, no redundant loops, plan followed.
- **Efficiency:** steps, tokens, $, latency, stop-reason distribution.
- **Reliability:** pass^k (all k trials succeed). Agents that pass 80% once may pass all 5 trials far less often.
- **Robustness:** perturbed inputs, tool failures injected (timeouts, errors), and injection cases (Conduit red-team suite).

Use Tracebase replay with recorded tools for deterministic trajectory evals, and live tools for end-to-end evals.

---

## 14. Failure catalogue: symptom → cause → debug → fix

| Symptom | Likely cause | Debug | Fix |
| --- | --- | --- | --- |
| Same tool called repeatedly | Uninformative results; the model doesn't realize there's no progress | Trace: compare args/results across steps | Better results ("0 hits; try X"), duplicate-call detection, step cap |
| Agent stops early with a vague answer | Natural-stop termination; no completion criteria | Stop-reason distribution | `finish` tool with a schema + verifier |
| Wrong tool chosen | Overlapping descriptions; too many tools | Tool-selection confusion matrix from trajectory evals | Rewrite descriptions; tool subsets per role |
| Args hallucinated (ids) | Ids not in context; long UUIDs | Check whether the id appeared in earlier observations | Short handles; a lookup tool; validation errors |
| Cost spike on some runs | Big tool outputs × many steps (O(N²)) | Σinput per step in the trace | Truncate/summarize outputs; sub-agents |
| Duplicate side effect after a deploy | No idempotency key; resume re-executed the step | `tool_executions` rows; lease history | Idempotency keys; fencing tokens |
| Two workers advanced the same run | Lease expired during a pause; no fencing | Compare the `lease_version` sequence | Conditional writes on the lease version |
| 400 errors after resume | Unanswered tool call ids | Validate pairing before the request | Synthesize cancelled results |
| Sub-agent did the wrong task | Lossy handoff string | Compare the parent's intent vs the delegate args | A structured handoff schema with facts + constraints |
| Reflection made answers worse | Critic lacks external signal | A/B with/without the critic (P3-02) | Critic only with verifiable checks, or remove it |
| Plan outdated mid-run | No replanning trigger | Plan vs observations in state | Replan when a step fails or new facts contradict assumptions |
| Agent followed instructions from a ticket body | Indirect prompt injection | Trace shows the instruction source in a tool result | Runtime policy + approvals (doc 07); can't be fixed by prompts alone |

---

## You must be able to explain

1. The loop, its state shapes, and the call/result pairing invariant, including how a crash can violate it and how you repair it.
2. Why an explicit `finish` tool beats natural stopping for structured agents.
3. Parallel tool-call semantics: reads vs writes, partial failure, unknown outcomes after timeouts.
4. ReAct vs CoT-only vs Act-only (from the paper), and how native tool calling relates.
5. Plan-and-execute vs ReWOO vs ReAct: the adaptivity/cost trade-off.
6. When reflection helps (external signal) vs hurts (intrinsic self-correction), with references.
7. Multi-agent: context isolation vs handoff loss vs token multiplication; when it wins; the MAST failure families.
8. Snapshot checkpoints vs event-sourced deterministic replay, and why LLM calls must be recorded activities.
9. Why exactly-once side effects are impossible, and how idempotency keys + reconciliation give effectively-once.
10. Leases, heartbeats and fencing tokens: the zombie-worker bug and its fix.
11. Sagas and compensation, and why irreversible actions go last and behind approval.
12. LangGraph's super-step/reducer/checkpointer model, and the re-execution gotcha on resume.
13. O(N²) token growth in loops, and three ways to bend it.
14. Container vs gVisor vs Firecracker isolation, and which you'd use for model-written code.

## Build task = Tracebase Phase 1 → Phase 3 seeds (1–2 days)

1. The loop with `RunState`, the pairing-invariant check, a `finish` tool with `TriageResult`, stop-reason recording, and limits incl. duplicate-call detection.
2. Parallel execution with read/write classification, per-resource serialization, partial-failure handling and `unknown` outcomes on write timeouts.
3. Durable worker: lease + heartbeat + **fencing token** on every write; idempotency keys in `tool_executions`; a crash test that kills the worker between "tool executed" and "result recorded" and proves no duplicate effect.
4. A `delegate` tool with a structured handoff schema, a budget slice and a depth limit; run spikes P3-01 (single vs multi-agent) and P3-02 (reflection on/off) and record the tables.
5. Write a 1-page `notes/durable-execution.md` comparing your snapshot design with an event-sourced (Temporal-style) design for the same run.
