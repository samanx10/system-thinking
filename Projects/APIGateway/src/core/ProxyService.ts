import { Request, Response, NextFunction } from "express";
import { createProxyMiddleware, Options } from "http-proxy-middleware";
import { RouteRule } from "../types";

/**
 * Verified against http-proxy-middleware@2.0.10's actual type
 * definitions (`onError`/`onProxyReq` top-level callbacks) so.. this
 * package's option shape has changed across major versions, so re-check
 * node_modules/http-proxy-middleware/dist/types.d.ts if you bump it.
 */
export class ProxyService {
  // One proxy instance per route, built once at startup and reused so..
  // building it per-request would be wasteful and would leak listeners.
  private readonly proxies = new Map<string, ReturnType<typeof createProxyMiddleware>>();

  constructor(routes: RouteRule[], private readonly timeoutMs = 5000) {
    for (const route of routes) {
      this.proxies.set(route.path, this.build(route));
    }
  }

  private build(route: RouteRule) {
    const options: Options = {
      target: route.target,
      changeOrigin: true,
      pathRewrite: { [`^${route.path}`]: "" },
      proxyTimeout: this.timeoutMs,
      timeout: this.timeoutMs,
      onError: (err, _req, res) => {
        console.error(`[proxy] ${route.path} -> ${route.target} failed:`, err.message);
        const r = res as Response;
        if (!r.headersSent) {
          const isTimeout = (err as NodeJS.ErrnoException).code === "ETIMEDOUT";
          r.status(isTimeout ? 504 : 502).json({
            error: isTimeout ? "Upstream timeout" : "Bad Gateway",
          });
        }
      },
    };
    return createProxyMiddleware(options);
  }

  middleware() {
    return (req: Request, res: Response, next: NextFunction) => {
      const route = req.matchedRoute;
      if (!route) {
        // shouldn't happen if Router ran first, but don't 500 blindly
        return res.status(500).json({ error: "Internal error: no matched route" });
      }
      const proxy = this.proxies.get(route.path)!;
      return proxy(req, res, next);
    };
  }
}
