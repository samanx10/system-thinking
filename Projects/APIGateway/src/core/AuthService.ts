import jwt from "jsonwebtoken";

export class AuthUnauthorizedError extends Error {}

export class AuthService {
  constructor(private readonly secret: string) {
    if (!secret || secret === "change-me") {
      console.warn("[auth] JWT_SECRET is unset or default so.. do not run this in production like this");
    }
  }

  /** Returns the decoded payload, or throws AuthUnauthorizedError. */
  verify(authorizationHeader: string | undefined): Record<string, unknown> {
    if (!authorizationHeader?.startsWith("Bearer ")) {
      throw new AuthUnauthorizedError("Missing or malformed Authorization header");
    }

    const token = authorizationHeader.slice("Bearer ".length);

    try {
      const payload = jwt.verify(token, this.secret);
      return typeof payload === "string" ? { sub: payload } : payload;
    } catch {
      throw new AuthUnauthorizedError("Invalid or expired token");
    }
  }
}
