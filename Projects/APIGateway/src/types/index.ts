export interface RouteRule {
  /** Path prefix this rule matches, e.g. "/users" */
  path: string;
  /** Backend base URL to forward matched requests to */
  target: string;
  /** Whether a valid JWT is required to access this route */
  auth: boolean;
  /** Token bucket config for this route. Omit to disable rate limiting. */
  rateLimit?: TokenBucketConfig;
}

export interface TokenBucketConfig {
  /** Max tokens the bucket can hold (i.e. max burst size) */
  capacity: number;
  /** Tokens added back per second (i.e. sustained request rate) */
  refillPerSec: number;
}

export interface GatewayConfig {
  routes: RouteRule[];
}

export interface RateLimitResult {
  allowed: boolean;
  remainingTokens: number;
  retryAfterMs?: number;
}

// Augment Express's Request with the route the Router matched, and the
// decoded JWT payload the AuthService attaches (when auth is required).
declare global {
  // eslint-disable-next-line @typescript-eslint/no-namespace
  namespace Express {
    interface Request {
      matchedRoute?: RouteRule;
      user?: Record<string, unknown>;
    }
  }
}
