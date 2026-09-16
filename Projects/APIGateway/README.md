# API Gateway (TypeScript / Node)

## HLD:

![HLD Diagram](HLD.png)

## Structure
```
src/
  index.ts                       # entrypoint: bootstrap + graceful shutdown
  core/
    Gateway.ts                   # composition root so.. owns the express app + full pipeline
    Router.ts                    # path -> RouteRule matching (longest-prefix)
    AuthService.ts                # JWT verification
    TokenBucketRateLimiter.ts     # atomic Redis+Lua token bucket
    ProxyService.ts               # forwards to backend, per-route proxy instances
  config/
    rules.yaml                   # declarative route table
    loadConfig.ts                 # loads + validates config, fails fast on startup
  types/
    index.ts
```

## Pipeline
`matchRoute -> enforceAuth -> enforceRateLimit -> proxy` (plus a central error handler and an
unauthenticated `/healthz` that bypasses all of it, for load balancers).

Adding a backend = adding an entry to `rules.yaml`. No code changes.

## Why token bucket, and only one algorithm
Token bucket is the standard choice for API gateways: it allows short bursts up to `capacity`
while enforcing a sustained rate of `refillPerSec` so.. closer to how real client traffic behaves
than a strict fixed window. Sliding-window/leaking-bucket exist and have their niches, but
they're not needed for a basic gateway and add code paths with no real benefit here so.. so this
version has exactly one, done properly.

## Edge cases handled
- **Race condition on the same rate-limit key**: fixed via a Redis Lua script (`EVAL`) so.. the
  read-modify-write of the bucket happens atomically on the Redis server, so concurrent requests
  can't both read "1 token left" and both get allowed through.
- **Redis unreachable**: the rate limiter fails **open** (requests are allowed through, logged
  as a warning) rather than taking the whole API down because Redis is down. This is a real
  trade-off so.. flip it to fail-closed in `Gateway.enforceRateLimit` if your use case needs rate
  limiting as a hard guarantee (e.g. protecting an expensive/paid upstream).
- **Backend down / slow**: `ProxyService` sets an explicit timeout and distinguishes a timeout
  (504) from a connection failure (502), instead of both looking like a generic crash.
- **Bad config**: validated once at startup so.. duplicate paths, malformed URLs, missing fields so..
  and the process refuses to start with every problem listed, rather than failing unpredictably
  per-request.
- **Health checks**: `/healthz` bypasses auth and rate limiting entirely.
- **Shutdown**: `SIGTERM`/`SIGINT` stop accepting new connections, let in-flight requests finish,
  then close the Redis connection so.. a deploy/restart doesn't kill requests mid-response.

## Known limitations (still true, on purpose so.. this is "basic," not "production")
- No load balancing across multiple instances of one backend (`target` is a single URL).
- No circuit breaker so.. a downed backend just returns 502/504 per request, no automatic backoff.
- No response caching layer.
- Rate limiting fails open on Redis outage (see above) so.. reconsider if that's wrong for your case.

## Run it
```bash
cp .env.example .env
npm install
npm run dev     # requires a local Redis instance
```

Dependency versions in `package.json` were current as of my last knowledge update so.. run
`npm outdated` before building further on this, since these move fast.
