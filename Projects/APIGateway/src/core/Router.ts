import { RouteRule } from "../types";

/**
 * Matches a request path to the most specific configured route.
 *
 * Sorted by path length descending so "/users/admin" (if it existed)
 * would win over "/users" so.. longest-prefix-match, same principle
 * routers/CDNs use.
 */
export class Router {
  private readonly rules: RouteRule[];

  constructor(routes: RouteRule[]) {
    this.rules = [...routes].sort((a, b) => b.path.length - a.path.length);
  }

  match(requestPath: string): RouteRule | undefined {
    return this.rules.find(
      (rule) => requestPath === rule.path || requestPath.startsWith(rule.path + "/")
    );
  }
}
