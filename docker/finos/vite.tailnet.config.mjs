// Official Vite 8 preview/server Tailnet Host allowlist & same-origin backend proxy overlay for
// FINOS Workspace (:1420). Parameterized strictly via TIER0_TAILSCALE_HOST, VITE_BACKEND_URL, and
// TIER0_FINOS_BACKEND_PROXY_TARGET (zero hardcoded private hostnames, zero wildcards).

const HOST_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
const PROXY_PREFIX_RE = /^\/[a-zA-Z0-9_-]{2,64}$/;
const DEFAULT_BACKEND_PROXY_PREFIX = "/_backend";
const DEFAULT_BACKEND_PROXY_TARGET = "http://backend:8000";
const RESERVED_SPA_PREFIXES = new Set([
  "/app",
  "/login",
  "/admin",
  "/assets",
  "/reset-password",
]);
const ALLOWED_PROXY_HOSTS = new Set(["backend", "127.0.0.1", "localhost"]);
const FORBIDDEN_PROXY_PORTS = new Set([4001, 4002, 7496, 7497, 8796, 8798, 9223]);

export function parseAllowedTailnetHosts(rawHost) {
  const normalized = String(rawHost ?? "").trim().replace(/\.$/, "").toLowerCase();
  if (
    !normalized ||
    normalized === "localhost" ||
    normalized === "127.0.0.1" ||
    normalized === "::1" ||
    normalized.startsWith(".") ||
    normalized.includes("*") ||
    normalized.includes(":") ||
    normalized.includes("/") ||
    normalized.length > 253
  ) {
    return [];
  }
  const labels = normalized.split(".");
  if (labels.some((label) => !HOST_LABEL_RE.test(label))) {
    return [];
  }
  return [normalized];
}

export function parseBackendProxyPrefix(rawPrefix) {
  const text = String(rawPrefix ?? "").trim();
  if (!text) {
    return DEFAULT_BACKEND_PROXY_PREFIX;
  }
  const normalized = text.replace(/\/+$/, "");
  if (!PROXY_PREFIX_RE.test(normalized) || RESERVED_SPA_PREFIXES.has(normalized.toLowerCase())) {
    return null;
  }
  return normalized;
}

export function parseBackendProxyTarget(rawTarget) {
  const text = String(rawTarget ?? "").trim();
  if (!text) {
    return DEFAULT_BACKEND_PROXY_TARGET;
  }
  if (/[\s*]/.test(text)) {
    return null;
  }
  let parsed;
  try {
    parsed = new URL(text);
  } catch {
    return null;
  }
  if (parsed.protocol !== "http:" || parsed.username || parsed.password) {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  if (!ALLOWED_PROXY_HOSTS.has(host)) {
    return null;
  }
  const port = parsed.port ? Number(parsed.port) : 80;
  if (!Number.isInteger(port) || port < 1 || port > 65535 || FORBIDDEN_PROXY_PORTS.has(port)) {
    return null;
  }
  return `${parsed.protocol}//${parsed.host}`;
}

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function buildBackendProxyKey(proxyPrefix) {
  return `^${escapeRegExp(proxyPrefix)}(?:/|\\?|$)`;
}

export function buildFinosTailnetViteConfig(env = process.env) {
  const allowedHosts = parseAllowedTailnetHosts(env.TIER0_TAILSCALE_HOST);
  const proxyPrefix = parseBackendProxyPrefix(env.VITE_BACKEND_URL);
  if (!proxyPrefix) {
    throw new Error(`Refused invalid VITE_BACKEND_URL proxy prefix: ${String(env.VITE_BACKEND_URL ?? "")}`);
  }
  const proxyTarget = parseBackendProxyTarget(env.TIER0_FINOS_BACKEND_PROXY_TARGET);
  if (!proxyTarget) {
    throw new Error(
      `Refused invalid TIER0_FINOS_BACKEND_PROXY_TARGET: ${String(env.TIER0_FINOS_BACKEND_PROXY_TARGET ?? "")}`,
    );
  }
  const proxyKey = buildBackendProxyKey(proxyPrefix);
  const proxy = {
    [proxyKey]: {
      target: proxyTarget,
      changeOrigin: true,
      ws: true,
      rewrite: (path) => {
        const stripped = path.slice(proxyPrefix.length);
        if (!stripped) {
          return "/";
        }
        if (stripped.startsWith("?")) {
          return `/${stripped}`;
        }
        return stripped.startsWith("/") ? stripped : `/${stripped}`;
      },
    },
  };
  return {
    root: process.cwd(),
    server: {
      port: 1420,
      strictPort: true,
      allowedHosts,
      proxy,
    },
    preview: {
      port: 1420,
      strictPort: true,
      allowedHosts,
      proxy,
    },
  };
}

export default buildFinosTailnetViteConfig();
