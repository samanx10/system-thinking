import "dotenv/config";
import { loadConfig } from "./config/loadConfig";
import { Gateway } from "./core/Gateway";

const config = loadConfig(); // throws + exits if config is invalid so.. fail fast, not at request time

const gateway = new Gateway(config, {
  jwtSecret: process.env.JWT_SECRET ?? "change-me",
  redisUrl: process.env.REDIS_URL ?? "redis://localhost:6379",
  proxyTimeoutMs: Number(process.env.PROXY_TIMEOUT_MS ?? 5000),
});

gateway.start(process.env.PORT ?? 8080);

// Graceful shutdown: let in-flight requests finish, close the Redis
// connection cleanly, then exit. Without this, a deploy/restart just
// kills in-flight client requests mid-response.
for (const signal of ["SIGTERM", "SIGINT"] as const) {
  process.on(signal, async () => {
    console.log(`\n[gateway] received ${signal}, shutting down...`);
    await gateway.stop();
    process.exit(0);
  });
}
