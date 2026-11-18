# 01 · Python for TS/Go Developers: Runtime Internals and Production Failure Modes

Goal: write async Python services (FastAPI, Pydantic, pytest) where you understand *what the runtime is doing*, so you can debug a stalled event loop, an exhausted pool or a leaking worker the way you'd debug Node or Go. This isn't a syntax tutorial: each section explains the mechanism, then the ways it fails in production.

Used by: every phase of Tracebase and Conduit. Especially Tracebase P1 (worker), P2 (tracing via contextvars), P6 (load test); Conduit P1 (CPU-heavy ingestion), P5 (pool + RLS).

---

## 1. Toolchain, and why each piece exists

| Need | Use | Why this one |
| --- | --- | --- |
| Interpreter + deps + venv + lock | **uv** | Single Rust binary: installs Python versions, resolves with PubGrub, writes a cross-platform `uv.lock`, ~10–100× faster than pip (approximate; varies) |
| Config | `pyproject.toml` (PEP 621 `[project]`) | The standard; replaces setup.py/requirements.txt |
| Lint + format | **ruff** | Replaces flake8 + isort + black + pyupgrade; one fast tool |
| Types | **pyright** (strict) or mypy | Pyright is faster and stricter on inference; matches the VS Code Pylance engine |
| Tests | pytest + pytest-asyncio (or anyio plugin) | Fixtures, parametrization |
| HTTP client | **httpx** | Sync + async, HTTP/2, timeouts are first-class |
| API | FastAPI on uvicorn | ASGI, Pydantic-native |
| Postgres | **asyncpg** (fastest, own protocol impl) or **psycopg 3** (sync + async, libpq) | asyncpg for raw speed; psycopg 3 if you want one driver for sync scripts and async services |
| Validation | Pydantic v2 | Rust core (§8) |
| Profiling | **py-spy** (sampling, attaches to a live process), `tracemalloc`, scalene | py-spy is the only one you can safely point at production |

### 1.1 How packaging actually works

- A **wheel** (`.whl`) is a zip of already-built files plus metadata. Its filename encodes compatibility: `pydantic_core-2.x-cp312-cp312-macosx_11_0_arm64.whl` → CPython 3.12 ABI, macOS arm64. A *pure* wheel is `py3-none-any`.
- If no wheel matches your platform, pip/uv falls back to the **sdist** and *builds* it, which needs compilers, Rust toolchains, system headers. **Failure story:** a Docker build on `python:3.12-alpine` (musl libc) finds no `manylinux` wheels for numpy/pydantic-core/asyncpg, tries to compile them, and fails or takes 20 minutes. Fix: use `-slim` (glibc) images, where `manylinux` wheels apply.
- **Resolution:** uv solves the full dependency graph (PubGrub: conflict-driven, gives explainable errors) and writes `uv.lock` with exact versions + hashes for *all* platforms. `uv sync --frozen` installs exactly the lock. Without a lock, two deploys a week apart can get different transitive versions, and AI SDKs release weekly, so this bites constantly.
- **Import system:** `import x` checks `sys.modules` (cache) → searches `sys.path` in order → executes the module's top-level code **once** → caches it. Consequences:
  - Import-time side effects (creating clients, reading env, connecting to DB) run during import, including in tests and CLI tools. Keep them in `lifespan`/factories.
  - Circular imports fail with partially initialized modules (`ImportError: cannot import name X (most likely due to a circular import)`). Fix by moving shared types into a leaf module, not by importing inside functions everywhere.
  - The script's directory is prepended to `sys.path`, so a local `json.py` or `typing.py` shadows the stdlib. (`python -I` isolates.)
- **Src layout** (`src/pkg/`) forces tests to import the *installed* package, which catches missing package data and bad imports that a flat layout hides.

### 1.2 Docker for Python services

```dockerfile
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv     # [verify tag]
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project              # deps layer, cached
COPY src ./src
RUN uv sync --frozen --no-dev
FROM python:3.12-slim
COPY --from=build /app /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
CMD ["uvicorn", "tracebase.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
```

`PYTHONUNBUFFERED=1` matters: without it stdout is block-buffered when not a TTY, so logs appear late or vanish when the container is killed.

---

## 2. CPython execution model

**Pipeline:** source → tokenizer → parser → AST → compiler → **bytecode** (code objects, cached in `__pycache__/*.pyc`) → executed by the interpreter loop (`ceval.c`), one opcode at a time on a per-frame value stack. `dis.dis(fn)` shows it.

- **3.11+ specializing adaptive interpreter (PEP 659):** after a few executions, generic opcodes are rewritten in place to type-specialized versions (`BINARY_OP` → `BINARY_OP_ADD_INT`, `LOAD_ATTR` → `LOAD_ATTR_INSTANCE_VALUE`) guarded by cheap type checks. That's why 3.11 was roughly 1.25× faster than 3.10 on average benchmarks (approximate; workload-dependent). A JIT exists as an experimental build option from 3.13 and is off by default **[verify status]**.
- **Everything is a heap object** with a header (refcount + type pointer). `sys.getsizeof(1)` is 28 bytes; a list of 1M Python floats is ~32 MB (8 B pointers + 24 B float objects), versus 8 MB as a NumPy float64 array. That's why embeddings live in NumPy/pgvector, never in Python lists, at scale.
- **Attribute lookup** walks the instance `__dict__` → class MRO. `__slots__` removes the per-instance dict (less memory, faster access); `@dataclass(slots=True)` gives you that for free.

### 2.1 Memory management

1. **Reference counting:** every reference increments, every drop decrements; at zero the object is freed *immediately* (deterministic: file closes when the last ref goes). Cost: every assignment touches memory, which is why the GIL exists (refcount updates aren't atomic).
2. **Cyclic garbage collector:** refcounting can't free cycles (A→B→A). A generational collector periodically scans container objects for unreachable cycles. Triggers are allocation-count thresholds, so GC pauses correlate with allocation bursts (parsing huge JSON from an LLM batch). `gc.freeze()` after startup is a known trick in forked worker models to avoid copy-on-write page touches.
3. **pymalloc** serves small objects (≤512 B) from arenas. **Failure story:** a worker parses a 200 MB document batch, peaks at 1.5 GB RSS, frees everything, and RSS stays at ~1.2 GB because partially used arenas can't be returned to the OS (fragmentation). It looks like a leak but isn't. Mitigations: process large batches in a subprocess or a Cloud Run job that exits, stream instead of materializing, and use `tracemalloc` snapshots to tell real leaks (growing per request) from high-water marks.

### 2.2 The GIL: exact semantics

- One mutex per interpreter. A thread must hold it to execute bytecode. A running thread is asked to drop it every **switch interval** (`sys.getswitchinterval()` = 5 ms by default) so other threads get a turn.
- It's **released** around blocking syscalls (socket recv, file read, `time.sleep`) and by C extensions that opt in (NumPy kernels, hashlib on large buffers, zlib, most of PyTorch). So **threads give real parallelism for I/O and for native-code work, and none for pure-Python CPU work.**
- **Convoy effect:** one CPU-bound thread plus I/O threads means each I/O thread, after its syscall returns, waits up to a switch interval to reacquire the GIL, so latency of I/O-heavy threads degrades under CPU load.
- **Free-threaded CPython (PEP 703):** `python3.13t` was experimental; 3.14 makes the free-threaded build officially supported but *not the default* (PEP 779) **[verify]**. It uses biased/deferred reference counting and per-object locks. Costs: slower single-threaded execution (a few % to ~10–20% depending on version; approximate) and C extensions must be rebuilt and declare support, or the GIL gets re-enabled. Don't build on it for these projects; know it exists for interviews.
- **Decision rule:** I/O concurrency → asyncio. Blocking libraries you can't replace → threads (`to_thread`). Pure-Python CPU work → processes (`ProcessPoolExecutor`, separate worker service, Cloud Run job). Numeric work → NumPy/PyTorch (releases the GIL).

### 2.3 Processes: start methods (this bites on macOS)

| Method | Mechanism | Default on | Hazard |
| --- | --- | --- | --- |
| `fork` | `fork()` copies the parent's memory (CoW) | Linux up to 3.13 | Child inherits **threads' locks in whatever state they were** (only the forking thread survives) → deadlocks; inherits open sockets/DB connections/event loop → corrupted shared connections |
| `spawn` | Fresh interpreter, re-imports your main module, pickles args | macOS (since 3.8), Windows | Needs `if __name__ == "__main__":` guard; args/results must be picklable; slower startup |
| `forkserver` | A clean server process forks children on request | Linux default from 3.14 **[verify]** | Safer fork |

**Failure story:** ingestion code creates an asyncpg pool, then uses `multiprocessing.Pool` with fork on Linux. Children inherit the pool's sockets, two processes interleave bytes on one Postgres connection, and you get protocol errors or wrong results. Rule: **create clients after the process starts**, never before forking. On your Mac the default is spawn, so this code works locally and breaks in a Linux container. Set the start method explicitly.

---

## 3. asyncio internals: how `await` actually works

You know Node's event loop. Python's is the same idea built from different parts, and the differences cause most production bugs.

### 3.1 The pieces

- **Coroutine object:** calling an `async def` returns a coroutine object and runs **nothing** (unlike a JS Promise, which starts executing synchronously until its first await). Coroutines are built on the generator protocol: `coro.send(None)` runs it until it hits an `await` on something not ready, which *yields* control back out.
- **Future:** a placeholder for a result with a list of done-callbacks. Awaiting a pending Future makes it `yield self` up the chain.
- **Task:** a Future subclass that *drives* a coroutine. `Task.__step()` calls `coro.send(...)`. If the coroutine yields a pending Future, the Task registers `__wakeup` as that Future's done-callback and returns. When the Future completes, the callback schedules `__step` again. **A Task is the unit of concurrency; a bare coroutine isn't.**
- **Event loop:** a loop over (a) the *ready queue* of callbacks (`call_soon`), (b) timers (a heap ordered by deadline, for `call_later`/`sleep`), and (c) the **selector** (epoll on Linux, kqueue on macOS; IOCP via the proactor on Windows), which reports which sockets are readable or writable. One iteration: compute the timeout until the next timer → `select()` → turn ready I/O into callbacks → run all ready callbacks.

```
loop iteration
 ├─ select(timeout) → socket 7 readable → schedule protocol.data_received
 ├─ run ready callbacks:
 │    Task A.__step → coro runs until `await reader.read()` → Future pending → yields
 │    Task B.__step → runs CPU-heavy json.loads(50MB) for 900 ms  ← NOTHING ELSE RUNS
 └─ repeat
```

**Mental model:** concurrency happens only at `await` points that actually suspend. Code between awaits is atomic with respect to other tasks, which makes many races impossible (no locking needed around in-memory state between awaits) but means *any* long synchronous stretch freezes everything.

### 3.2 `uvloop`

A drop-in event loop built on libuv (Node's loop). Uvicorn uses it automatically if installed. Typically 2–4× faster loop overhead (approximate). The semantics are the same.

### 3.3 Creating concurrency correctly

```python
# Sequential (common accident): total = sum of latencies
a = await call_llm(p1); b = await call_llm(p2)

# Concurrent
a, b = await asyncio.gather(call_llm(p1), call_llm(p2))

# Structured (3.11+): if one fails, the others are CANCELLED and you get an ExceptionGroup
async with asyncio.TaskGroup() as tg:
    ta = tg.create_task(call_llm(p1))
    tb = tg.create_task(call_llm(p2))
# handle with: except* RateLimitError as eg: ...
```

`gather` vs `TaskGroup` (choose deliberately):

| | `gather` | `TaskGroup` |
| --- | --- | --- |
| On first exception | Propagates it; **other awaitables keep running** (orphaned unless you cancel) | Cancels siblings, waits for them, raises `ExceptionGroup` |
| `return_exceptions=True` | Collects exceptions as results | N/A |
| Use for | "Run all, I'll inspect each result" (parallel tool calls where one failure becomes an error result) | "All-or-nothing" sub-steps |

For agent parallel tool calls you usually want gather-with-`return_exceptions=True`, because each tool failure becomes an error *result* for the model [AI-05 §1].

### 3.4 Cancellation semantics (the hardest part)

- `task.cancel()` sets a flag. At the coroutine's next suspension point, `CancelledError` is **thrown into** it at that `await`.
- `CancelledError` derives from `BaseException` (since 3.8), so `except Exception:` doesn't catch it, which is intentional.
- **Never swallow it.** If you catch it for cleanup, re-raise. **Failure story:** a retry decorator does `except BaseException: retry`, the shutdown cancels the worker task, the decorator retries forever, and Cloud Run's SIGTERM grace period expires → SIGKILL mid-checkpoint → a duplicated tool call on restart. Fix: catch specific exceptions only, and use the idempotency keys from [AI-05 §4].
- Timeouts: `async with asyncio.timeout(30):` (3.11+) cancels the inner work and converts the cancellation into `TimeoutError` at the context-manager boundary. `asyncio.wait_for` does the same for one awaitable.
- **Cancellation doesn't stop threads.** `await asyncio.to_thread(sdk_call)` + timeout: the await is cancelled, but the thread keeps running the blocking call to completion. The HTTP request to the LLM still finishes and still bills. That's why native async clients with real timeouts beat threadpool-wrapped sync clients.
- **Shielding:** `await asyncio.shield(write_checkpoint())` prevents an outer cancel from interrupting a critical write. Use it sparingly, for the "must finish" step only.

### 3.5 Fire-and-forget tasks get garbage collected

The loop keeps only **weak references** to tasks. `asyncio.create_task(send_metrics())` without storing the result can be garbage-collected mid-flight, and the coroutine silently never finishes. (The Python docs explicitly warn about this.)

```python
_background: set[asyncio.Task] = set()
def spawn(coro):
    t = asyncio.create_task(coro)
    _background.add(t); t.add_done_callback(_background.discard)
    return t
```

Also: an exception in an un-awaited task is only reported as "Task exception was never retrieved" when the task is GC'd, often never. Always attach a done-callback that logs exceptions.

### 3.6 contextvars: how per-request state flows through async code

- `ContextVar` is like a thread-local, but for async tasks. **Each Task snapshots (copies) the current context when it's created.** Changes inside the child are invisible to the parent; changes in the parent after creation are invisible to the child.
- This is exactly what you need for tracing [AI-08 §2]: set `current_span` in the parent, and every child task created inside the span sees it as the parent.
- Gotchas: (1) `loop.run_in_executor` does **not** propagate context; `asyncio.to_thread` **does** (it copies the context). (2) If you create long-lived worker tasks at startup, they capture the *startup* context forever, so set the span var inside the per-job function, not around the worker creation. (3) Callbacks scheduled with `call_soon` take an explicit `context=` argument.

### 3.7 Finding blocking code (event-loop starvation)

**Symptoms:** p99 latency explodes while CPU is moderate, health checks time out under load (Cloud Run kills "healthy" instances), SSE streams stutter, and all requests slow down at once rather than just one.

**Diagnosis toolkit:**
1. `PYTHONASYNCIODEBUG=1` (or `asyncio.run(main(), debug=True)`): logs any callback/step taking longer than `loop.slow_callback_duration` (default 100 ms) with the offending coroutine. It also tracks where never-awaited coroutines were created.
2. `py-spy dump --pid N` on the live process: if the main thread's stack sits inside `requests`, `ssl.read`, `json.loads`, `pypdf` or `time.sleep`, you found the blocker.
3. A loop-lag probe: a task doing `t=loop.time(); await asyncio.sleep(0.1); lag = loop.time()-t-0.1`, exported as a metric. Any lag above ~50 ms under normal load is a bug.

**Usual culprits in AI services:** a sync SDK client inside `async def`; `requests` instead of httpx; PDF parsing or tokenization (CPU) in the request path; big `json.dumps` of traces; synchronous logging handlers writing to a slow sink; DNS resolution in some sync libraries.

---

## 4. ASGI, uvicorn, FastAPI: the request lifecycle

### 4.1 ASGI

An ASGI app is `async def app(scope, receive, send)`. `scope` is a dict (type `http`/`websocket`/`lifespan`, path, headers). `receive()` yields body chunks and disconnect events; `send()` emits `http.response.start` then `http.response.body` chunks. Streaming (SSE) is just many `send` calls with `more_body=True`.

**Uvicorn** parses HTTP (httptools/h11), builds the scope, and calls your app inside the event loop. The **lifespan** protocol sends `startup`/`shutdown` events, which FastAPI maps to your `lifespan` context manager (create pools there, close them on shutdown).

### 4.2 Where your code runs in FastAPI

| You write | Runs on | Consequence |
| --- | --- | --- |
| `async def endpoint` | The event loop | Must never block |
| `def endpoint` (sync) | AnyIO **threadpool**, default limit **40 threads** **[verify]** | Blocking is OK, but at 40 concurrent slow requests (e.g. 30 s LLM calls) every further sync request queues. **Silent throughput cap** |
| `async def` dependency | Event loop | Same rule |
| `def` dependency | Threadpool | Counts against the same 40 |
| Dependency with `yield` | Setup before the endpoint, teardown after | Exactly when the teardown runs relative to sending the response changed across FastAPI versions **[verify]**. Don't put a long transaction in it |

**Dependency resolution:** FastAPI builds a dependency graph from the signatures at startup. Per request it resolves the graph, **caching each dependency within that request** (the same `get_db` used by two sub-dependencies runs once) unless `use_cache=False`.

### 4.3 Streaming and disconnects

For SSE (Tracebase live traces), check `await request.is_disconnected()` or handle the `CancelledError` raised when the client goes away; otherwise you keep generating (and paying for) tokens nobody reads. Proxies (Cloud Run's front end, Nginx) may buffer: send the header `X-Accel-Buffering: no` for Nginx, keep-alive comments every ~15 s, and know the platform's max request duration [AI-12 §3].

### 4.4 Production failure: connection-pool exhaustion (the AI-specific variant)

Classic version: pool size 10 × 50 Cloud Run instances = 500 connections > Postgres `max_connections` → `too many clients`. Fix: cap instances, size pools small (2–5), use the Cloud SQL connector, or put PgBouncer in transaction mode in front.

**AI-specific version, the one that'll actually hit you:** the handler opens a transaction, inserts the run row, **awaits the LLM for 20 s**, then updates the row and commits. The connection is checked out for 20 s, so a pool of 10 serves 0.5 req/s and requests queue on `pool.acquire()`. Long-held transactions also hold row locks and block vacuum. **Rule: never hold a DB connection or open transaction across an LLM or tool call.** Write → release → call the model → reacquire → write. That's why Tracebase checkpoints are separate short transactions.

---

## 5. Pydantic v2 internals

- **pydantic-core is Rust.** When a `BaseModel` subclass is defined, Pydantic builds a *core schema* (a tree describing every field's validator) and compiles it into a Rust validator once. Validation then runs mostly in Rust. That's why v2 is roughly 5–50× faster than v1 (approximate; depends heavily on model shape).
- `Model.model_validate_json(raw)` parses JSON **in Rust directly into validation**. It's faster and more memory-efficient than `json.loads` + `model_validate`. Use it for LLM outputs.
- **Lax vs strict:** by default (lax) `"1"` → `1`, `"true"` → `True`, `1.0` → `1`. For LLM output that's sometimes what you want (models emit `"3"`) and sometimes dangerous (`"yes"` silently becoming `True` in a permissions field). Use `ConfigDict(strict=True)` or `Field(strict=True)` on sensitive fields.
- `extra="forbid"` rejects unknown keys. Essential for tool-argument models (Conduit P4), so an agent can't smuggle `{"tenant_id": "other"}` into a model that would otherwise ignore it, or that a later `**args` spread would forward.
- **Discriminated unions** (`Annotated[Union[A, B], Field(discriminator="type")]`): the validator jumps straight to the right variant by the tag. That's faster and gives one clear error instead of N "tried every variant" errors. Model tool calls/events this way.
- `TypeAdapter(list[Chunk])` validates non-model types and generates their JSON schema.
- **Serialization:** `model_dump()` returns Python objects (datetime stays datetime); `model_dump(mode="json")` returns JSON-safe types. `model_dump_json()` serializes in Rust.
- **JSON Schema for LLMs:** `model_json_schema()` emits `$defs`/`$ref`, `anyOf` for Optionals, etc. Provider structured-output features support only a *subset* of JSON Schema, and unsupported keywords are either rejected or silently ignored **[verify per provider]**. Test your schema against the provider; flatten nested refs if needed [AI-03 §4].

---

## 6. Typing that pays off in AI code

```python
from typing import Literal, Protocol, TypedDict, Annotated, assert_never

Role = Literal["user", "assistant", "tool"]

class ModelClient(Protocol):                      # structural: any class with this method fits (like a TS interface)
    async def generate(self, req: "GenRequest") -> "GenResult": ...

def handle(ev: "Event") -> None:
    match ev:                                     # structural pattern matching (3.10+)
        case ToolCall(name=n, args=a): ...
        case FinalAnswer(text=t): ...
        case _ as unreachable: assert_never(unreachable)   # pyright errors if a variant is unhandled
```

- Type hints are **erased at runtime** (stored in `__annotations__`, not enforced). Pyright checks them statically, and Pydantic enforces them at boundaries. Inside the core, trust the types; at boundaries (HTTP, LLM output, DB rows, env), validate.
- `Protocol` + a fake implementation = testable model clients without mocking libraries.
- Use `Decimal` or integer micro-dollars for money (cost accounting, Tracebase P2). `0.1 + 0.2 != 0.3` in float, and summing millions of float costs drifts.

---

## 7. Language semantics that cause real bugs

| Trap | Mechanism | Failure | Fix |
| --- | --- | --- | --- |
| Mutable default arg | Default evaluated **once** at `def` time and stored on the function object | `def run(msgs=[])` leaks conversation history between requests | `None` sentinel |
| Late-binding closures | Closures capture *variables*, not values; lookup happens at call time | `[lambda: call(t) for t in tools]` → every lambda uses the last tool | Default-arg binding `lambda t=t:` or `functools.partial` |
| Truthiness | `0`, `""`, `[]`, `{}`, `None` are falsy | `if not budget:` treats budget 0 as "no budget set" | `is None` |
| `is` vs `==` | identity vs value; small ints/strings interned | `x is 1000` true in one context, false in another | `==` except for `None`/sentinels |
| Naive datetimes | `datetime.now()` has no tz | Lease expiry compared across services in different TZs | `datetime.now(UTC)`; store `timestamptz` |
| Shadowed stdlib | `sys.path[0]` is the script's dir | Your `tokenize.py` breaks imports deep inside libraries | Don't name modules after the stdlib |
| Exceptions in generators | Errors surface at iteration time, not creation | Streaming endpoint fails after headers were sent → client sees a truncated stream with 200 | Validate before starting the stream; send an error event in-stream |
| Unawaited coroutine | Calling an async fn without await creates an object, then drops it | Tool "ran" but nothing happened; only a `RuntimeWarning` | Pyright `reportUnusedCoroutine`; debug mode |

---

## 8. Testing the deterministic shell

- **Fake, don't mock:** `FakeModelClient(script=[ToolCallResult(...), FinalResult(...)])` implementing the Protocol. Assertions are about what your loop did with the responses: span rows, checkpoints, tool executions.
- **Async tests:** pytest-asyncio's event-loop scope matters. Pools created in a session-scoped fixture but used from function-scoped loops raise `attached to a different loop`. Keep loop and resource scopes aligned.
- **DB tests:** a real Postgres in docker (testcontainers or compose), a transaction per test rolled back at the end. SQLite isn't Postgres (no `SKIP LOCKED`, no pgvector, different locking).
- **Property tests** (Hypothesis) for parsers/chunkers: "chunks re-concatenate to the original text minus normalized whitespace", "no chunk exceeds the max tokens".
- **Behavior of the model** is evaluated, not unit-tested [AI-06].

---

## 9. Performance: knowing where time goes

1. Measure first: `py-spy record -o flame.svg --pid N` (a sampling flame graph in production, low overhead); `py-spy top` for live view.
2. Usual hotspots in AI services: JSON (de)serialization of large traces (use `orjson` or Pydantic's Rust path), tokenization (use the provider's count API or a Rust tokenizer like `tiktoken`/`tokenizers`), Python-loop similarity math (vectorize with NumPy or push it to pgvector), regex-heavy cleaning (precompile; consider `re2` for untrusted patterns).
3. Concurrency limits beat raw speed: an `asyncio.Semaphore` sized to the provider's rate limit plus queue depth metrics prevent 429 storms that cost more time than any micro-optimization.

---

## You must be able to explain

1. What happens, mechanically, between `await client.generate()` suspending and resuming (Task, Future, selector, callback).
2. Why a sync SDK call inside `async def` degrades *every* request, and three ways to detect it in production.
3. `gather` vs `TaskGroup` on failure, and which you'd use for parallel tool calls.
4. Why swallowing `CancelledError` can cause duplicate side effects after a deploy.
5. Why cancelling `to_thread` doesn't cancel the work, and what that costs with LLM calls.
6. How contextvars give each async task its own parent span, and the run_in_executor gotcha.
7. FastAPI sync vs async endpoints: where each runs, and the threadpool cap.
8. Why you never hold a DB transaction across an LLM call.
9. Fork vs spawn and the inherited-connection bug.
10. Lax vs strict Pydantic validation for LLM outputs, and `extra="forbid"` for tool args.

## Build task (3 h)

`uv init pyplay`. Build `POST /summarize` (async, httpx to any LLM, 30 s timeout via `asyncio.timeout`, tenacity retries on 429/5xx only, Pydantic `model_validate_json` with strict fields) and `GET /stream` (SSE that stops when the client disconnects). Then **break it:** add a `time.sleep(2)` inside one async endpoint, load-test with k6 at 20 VUs, and observe the effect on the other endpoint's p99 and the asyncio debug log. Fix it with `to_thread`, then with a native async call, and compare. Add a loop-lag metric. Write the findings in `notes/python-runtime.md`.
