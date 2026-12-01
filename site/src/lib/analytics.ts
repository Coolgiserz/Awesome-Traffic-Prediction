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

/** Resolve either a GoatCounter site code or an HTTPS custom/self-hosted base URL. */
export function resolveGoatCounter(raw?: string | null): GoatCounterConfig | null {
  const val = (raw ?? '').trim();
  if (!val) return null;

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
