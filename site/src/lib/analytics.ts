/**
 * analytics.ts — build-time configuration resolver for optional GoatCounter analytics.
 *
 * When GOATCOUNTER_CODE is unset or invalid, resolves to null so the static build
 * emits zero third-party scripts or visitor counter markup.
 */

export interface GoatCounterConfig {
  baseUrl: string;
  countEndpoint: string;
  totalJsonUrl: string;
}

const SITE_CODE_RE = /^[a-z0-9][a-z0-9-]{0,61}$/i;
const BARE_GC_DOMAIN_RE = /^[a-z0-9][a-z0-9-]{0,61}\.goatcounter\.com(\/.*)?$/i;
const SCRIPT_ATTR_RE = /data-goatcounter=(["'])([^"']+)\1/i;

/** Resolve a GoatCounter site code, bare domain, snippet, or HTTPS base URL. */
export function resolveGoatCounter(raw?: string | null): GoatCounterConfig | null {
  let val = (raw ?? '').trim().replace(/^(['"])(.*)\1$/, '$2').trim();
  if (!val) return null;

  const attrMatch = val.match(SCRIPT_ATTR_RE);
  if (attrMatch) {
    val = attrMatch[2].trim();
  }
  if (val.startsWith('//')) {
    val = `https:${val}`;
  } else if (BARE_GC_DOMAIN_RE.test(val)) {
    val = `https://${val}`;
  }

  let baseUrl: string | null = null;
  if (SITE_CODE_RE.test(val)) {
    baseUrl = `https://${val.toLowerCase()}.goatcounter.com`;
  } else if (val.startsWith('https://')) {
    try {
      const u = new URL(val);
      if (u.protocol !== 'https:' || !u.hostname) return null;
      let cleanPath = u.pathname.replace(/\/+$/, '');
      if (cleanPath.endsWith('/count')) {
        cleanPath = cleanPath.slice(0, -'/count'.length).replace(/\/+$/, '');
      }
      baseUrl = `${u.origin}${cleanPath}`;
    } catch {
      return null;
    }
  }

  if (!baseUrl) return null;

  return {
    baseUrl,
    countEndpoint: `${baseUrl}/count`,
    totalJsonUrl: `${baseUrl}/counter/TOTAL.json`,
  };
}
