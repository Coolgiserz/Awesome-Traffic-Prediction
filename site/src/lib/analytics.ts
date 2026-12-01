/**
 * analytics.ts — build-time configuration resolver for optional Cloudflare Web Analytics.
 *
 * When CF_ANALYTICS_TOKEN is unset or invalid, resolves to null so the static build
 * emits zero third-party scripts.
 */

export interface CloudflareAnalyticsConfig {
  token: string;
  beaconSrc: string;
}

const TOKEN_RE = /^[a-z0-9_-]{16,64}$/i;
const SNIPPET_TOKEN_RE = /"token"\s*:\s*"([^"]+)"/i;

/** Resolve either a raw Cloudflare Web Analytics token or a pasted beacon snippet. */
export function resolveCloudflareAnalytics(raw?: string | null): CloudflareAnalyticsConfig | null {
  let val = (raw ?? '').trim().replace(/^(['"])(.*)\1$/, '$2').trim();
  if (!val) return null;

  const snippetMatch = val.match(SNIPPET_TOKEN_RE);
  if (snippetMatch) {
    val = snippetMatch[1].trim();
  }

  if (!TOKEN_RE.test(val)) return null;

  return {
    token: val,
    beaconSrc: 'https://static.cloudflareinsights.com/beacon.min.js',
  };
}
