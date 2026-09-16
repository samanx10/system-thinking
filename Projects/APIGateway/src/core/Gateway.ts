import express, { Application, Request, Response, NextFunction } from "express";
import { Server } from "http";
import { GatewayConfig } from "../types";
import { Router } from "./Router";
import { AuthService, AuthUnauthorizedError } from "./AuthService";
import { TokenBucketRateLimiter } from "./TokenBucketRateLimiter";
import { ProxyService } from "./ProxyService";

export interface GatewayOptions {
  jwtSecret: string;
  redisUrl: string;
  proxyTimeoutMs?: number;
}

export class Gateway {
  private readonly app: Application;
  private readonly router: Router;
  private readonly auth: AuthService;
  private readonly rateLimiter: TokenBucketRateLimiter;
  private readonly proxy: ProxyService;
  private server?: Server;

  constructor(config: GatewayConfig, opts: GatewayOptions) {
    this.router = new Router(config.routes);
    this.auth = new AuthService(opts.jwtSecret);
    this.rateLimiter = new TokenBucketRateLimiter(opts.redisUrl);
    this.proxy = new ProxyService(config.routes, opts.proxyTimeoutMs);

    this.app = express();
    this.registerRoutes();
  }

  private registerRoutes() {
    // Health check bypasses the whole pipeline so.. load balancers/orchestrators
    // hit this constantly and it must not count against auth or rate limits.
    this.app.get("/healthz", (_req, res) => res.status(200).json({ status: "ok" }));

    this.app.use(this.matchRoute);
    this.app.use(this.enforceAuth);
    this.app.use(this.enforceRateLimit);
    this.app.use(this.proxy.middleware());

    // Centralized error handler so.. anything a middleware calls next(err)
    // with, or throws synchronously, ends up here as one consistent
    // error shape instead of an unhandled 500 with a stack trace leaked
    // to the client.
    this.app.use(this.errorHandler);
  }

  private matchRoute = (req: Request, res: Response, next: NextFunction) => {
    const route = this.router.match(req.path);
    if (!route) {
      return res.status(404).json({ error: `No route configured for ${req.path}` });
    }
    req.matchedRoute = route;
    next();
  };

  private enforceAuth = (req: Request, res: Response, next: NextFunction) => {
    if (!req.matchedRoute!.auth) return next();

    try {
      req.user = this.auth.verify(req.headers.authorization);
      next();
    } catch (err) {
      if (err instanceof AuthUnauthorizedError) {
        return res.status(401).json({ error: err.message });
      }
      next(err);
    }
  };

  private enforceRateLimit = async (req: Request, res: Response, next: NextFunction) => {
    const rateLimit = req.matchedRoute!.rateLimit;
    if (!rateLimit) return next();

    // Key by client IP + route so one noisy client on /users doesn't
    // affect their own limit on /orders.
    const key = `${req.ip}:${req.matchedRoute!.path}`;

    try {
      const result = await this.rateLimiter.consume(key, rateLimit);

      res.setHeader("X-RateLimit-Remaining", Math.floor(result.remainingTokens).toString());

      if (!result.allowed) {
        res.setHeader("Retry-After", Math.ceil((result.retryAfterMs ?? 1000) / 1000).toString());
        return res.status(429).json({ error: "Too Many Requests" });
      }
      next();
    } catch (err) {
      // Deliberate trade-off: if Redis is unreachable, fail OPEN (let the
      // request through) rather than taking the entire API down because
      // the rate limiter is unavailable. This favors availability over
      // strict enforcement so.. flip to fail-closed here if your use case
      // needs rate limiting to be a hard guarantee (e.g. cost control on
      // an expensive upstream).
      console.error("[gateway] rate limiter unavailable, failing open:", (err as Error).message);
      next();
    }
  };

  private errorHandler = (err: Error, _req: Request, res: Response, _next: NextFunction) => {
    console.error("[gateway] unhandled error:", err);
    if (!res.headersSent) {
      res.status(500).json({ error: "Internal Gateway Error" });
    }
  };

  start(port: number | string): Server {
    this.server = this.app.listen(port, () => {
      console.log(`API Gateway listening on :${port}`);
    });
    return this.server;
  }

  /** Graceful shutdown: stop accepting new connections, then close Redis. */
  async stop(): Promise<void> {
    await new Promise<void>((resolve, reject) => {
      if (!this.server) return resolve();
      this.server.close((err) => (err ? reject(err) : resolve()));
    });
    await this.rateLimiter.close();
  }
}
