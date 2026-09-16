import Redis from "ioredis";
import { RateLimitResult, TokenBucketConfig } from "../types";

/**
 * Runs entirely on the Redis server in one atomic step (Lua scripts are
 * single-threaded in Redis), so concurrent requests hitting the same key
 * can't both read "3 tokens left" and both be allowed through so.. that race
 * is exactly what killed the plain GET-then-SET version.
 *
 * KEYS[1] = bucket key
 * ARGV[1] = capacity
 * ARGV[2] = refillPerSec
 * ARGV[3] = now (ms, from the app so.. Redis TIME isn't safe to rely on
 *           across a replica/cluster, and app-side "now" is precise
 *           enough for rate limiting purposes)
 * ARGV[4] = tokens requested for this call (always 1 for us, kept
 *           configurable in case a route ever wants to weight requests)
 */
const TOKEN_BUCKET_SCRIPT = `
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refillPerSec = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local bucket = redis.call("HMGET", key, "tokens", "ts")
local tokens = tonumber(bucket[1])
local ts = tonumber(bucket[2])

if tokens == nil then
  tokens = capacity
  ts = now
end

local elapsedSec = math.max(0, now - ts) / 1000
tokens = math.min(capacity, tokens + elapsedSec * refillPerSec)

local allowed = 0
if tokens >= requested then
  tokens = tokens - requested
  allowed = 1
end

redis.call("HMSET", key, "tokens", tokens, "ts", now)
redis.call("EXPIRE", key, 3600)

return { allowed, tostring(tokens) }
`;

export class TokenBucketRateLimiter {
  private redis: Redis;

  constructor(redisUrl: string) {
    this.redis = new Redis(redisUrl, {
      // don't let a slow/dead Redis hang requests indefinitely
      commandTimeout: 200,
      maxRetriesPerRequest: 1,
    });
    this.redis.on("error", (err) => {
      console.error("[rate-limiter] redis connection error:", err.message);
    });
    this.redis.defineCommand("tokenBucket", {
      numberOfKeys: 1,
      lua: TOKEN_BUCKET_SCRIPT,
    });
  }

  /**
   * @param key unique identifier for who/what is being limited, e.g. `${clientIp}:${routePath}`
   */
  async consume(key: string, cfg: TokenBucketConfig): Promise<RateLimitResult> {
    const now = Date.now();

    // @ts-expect-error so.. dynamically registered via defineCommand above;
    // ioredis has no static type for custom commands
    const [allowed, remaining] = await this.redis.tokenBucket(
      `tb:${key}`,
      cfg.capacity,
      cfg.refillPerSec,
      now,
      1
    );

    const remainingTokens = Number(remaining);

    if (allowed === 1) {
      return { allowed: true, remainingTokens };
    }

    const deficitTokens = 1 - remainingTokens;
    const retryAfterMs = Math.ceil((deficitTokens / cfg.refillPerSec) * 1000);
    return { allowed: false, remainingTokens: 0, retryAfterMs };
  }

  async close(): Promise<void> {
    await this.redis.quit();
  }
}
