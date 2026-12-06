// Official Vite 8 preview/server Tailnet Host allowlist overlay for FINOS Workspace (:1420).
// Parameterized strictly via TIER0_TAILSCALE_HOST (zero hardcoded private hostnames, zero wildcards).

const HOST_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;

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

export function buildFinosTailnetViteConfig(env = process.env) {
  const allowedHosts = parseAllowedTailnetHosts(env.TIER0_TAILSCALE_HOST);
  return {
    root: process.cwd(),
    server: {
      port: 1420,
      strictPort: true,
      allowedHosts,
    },
    preview: {
      port: 1420,
      strictPort: true,
      allowedHosts,
    },
  };
}

export default buildFinosTailnetViteConfig();
