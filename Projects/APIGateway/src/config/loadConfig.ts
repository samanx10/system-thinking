import fs from "fs";
import path from "path";
import yaml from "js-yaml";
import { GatewayConfig, RouteRule } from "../types";

export class ConfigError extends Error {}

/**
 * Loads and validates rules.yaml. Validation happens once, at startup,
 * and fails loudly with every problem found (not just the first)
 * a gateway with a bad config should refuse to start, not serve
 * requests with undefined behavior.
 */
export function loadConfig(configPath = path.join(__dirname, "rules.yaml")): GatewayConfig {
  const raw = fs.readFileSync(configPath, "utf-8");
  const parsed = yaml.load(raw) as GatewayConfig;

  const errors = validate(parsed);
  if (errors.length > 0) {
    throw new ConfigError(
      `Invalid config at ${configPath}:\n` + errors.map((e) => `  - ${e}`).join("\n")
    );
  }

  return parsed;
}

function validate(config: GatewayConfig): string[] {
  const errors: string[] = [];

  if (!config?.routes || !Array.isArray(config.routes) || config.routes.length === 0) {
    return ["`routes` must be a non-empty array"];
  }

  const seenPaths = new Set<string>();

  config.routes.forEach((route, i) => validateRoute(route, i, seenPaths, errors));

  return errors;
}

function validateRoute(route: RouteRule, i: number, seenPaths: Set<string>, errors: string[]) {
  const prefix = `routes[${i}]`;

  if (!route.path?.startsWith("/")) {
    errors.push(`${prefix}.path must start with "/" (got "${route.path}")`);
  } else if (seenPaths.has(route.path)) {
    errors.push(`${prefix}.path "${route.path}" is duplicated`);
  } else {
    seenPaths.add(route.path);
  }

  if (!isValidUrl(route.target)) {
    errors.push(`${prefix}.target must be a valid absolute URL (got "${route.target}")`);
  }

  if (typeof route.auth !== "boolean") {
    errors.push(`${prefix}.auth must be true or false`);
  }

  if (route.rateLimit) {
    const { capacity, refillPerSec } = route.rateLimit;
    if (!(capacity > 0)) errors.push(`${prefix}.rateLimit.capacity must be > 0`);
    if (!(refillPerSec > 0)) errors.push(`${prefix}.rateLimit.refillPerSec must be > 0`);
  }
}

function isValidUrl(value: string): boolean {
  try {
    new URL(value);
    return true;
  } catch {
    return false;
  }
}
