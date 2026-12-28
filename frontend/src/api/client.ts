import type { TokenPairResponse } from '../types/api';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1';

const ACCESS_KEY = 'tip_access_token';
const REFRESH_KEY = 'tip_refresh_token';
const AUTH_EXPIRED_EVENT = 'tip:auth-expired';
const AUTH_REFRESH_LOCK_NAME = 'tip_auth_token_refresh_lock';
const AUTH_CHANNEL_NAME = 'tip_auth_refresh';

const NON_REFRESHABLE_AUTH_PATHS = ['/auth/login', '/auth/register', '/auth/refresh', '/auth/logout'];

let inflightRefresh: Promise<boolean> | null = null;
let authSessionEpoch = 0;

export function broadcastAuthEvent(type: 'refreshed' | 'cleared' | 'switched'): void {
  try {
    if (typeof BroadcastChannel !== 'undefined') {
      const ch = new BroadcastChannel(AUTH_CHANNEL_NAME);
      ch.postMessage({ type });
      ch.close();
    }
  } catch {
    // Ignore environments without BroadcastChannel support
  }
}

function dispatchSessionExpired(): void {
  if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
    window.dispatchEvent(new CustomEvent(AUTH_EXPIRED_EVENT));
  }
}

export function getAccessToken(): string | null {
  return localStorage.getItem(ACCESS_KEY);
}

export function getRefreshToken(): string | null {
  return localStorage.getItem(REFRESH_KEY);
}

export function setTokens(
  pair: Pick<TokenPairResponse, 'access_token' | 'refresh_token'>,
  broadcastType?: 'refreshed' | 'switched'
): void {
  localStorage.setItem(ACCESS_KEY, pair.access_token);
  localStorage.setItem(REFRESH_KEY, pair.refresh_token);
  if (broadcastType) {
    broadcastAuthEvent(broadcastType);
  }
}

export function clearTokens(): void {
  authSessionEpoch += 1;
  localStorage.removeItem(ACCESS_KEY);
  localStorage.removeItem(REFRESH_KEY);
  broadcastAuthEvent('cleared');
}

export function __resetRefreshStateForTests(): void {
  inflightRefresh = null;
  authSessionEpoch = 0;
}

export class ApiError extends Error {
  /** HTTP status, or 0 when the server could not be reached. */
  status: number;
  code: string;
  /** Explanation written by the API (English), if it sent one. */
  detail: string | null;

  constructor(status: number, message: string, code = 'api_error', detail: string | null = null) {
    super(message);
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

function isNonRefreshableAuthPath(path: string): boolean {
  return NON_REFRESHABLE_AUTH_PATHS.some((p) => path === p || path.startsWith(`${p}?`));
}

async function executeRefreshLocked(
  initialRefreshToken: string,
  failedAccessToken: string | null,
  startEpoch: number
): Promise<boolean> {
  // Re-check storage after acquiring cross-tab lock: another tab may already have rotated the token
  if (authSessionEpoch !== startEpoch) {
    return false;
  }
  const currentRefresh = getRefreshToken();
  const currentAccess = getAccessToken();
  if (!currentRefresh) {
    return false;
  }
  if (
    currentAccess &&
    ((failedAccessToken && currentAccess !== failedAccessToken) || currentRefresh !== initialRefreshToken)
  ) {
    // Another tab already completed rotation safely (even if it finished before our 401 returned)
    return true;
  }

  try {
    const res = await fetch(`${API_BASE}/auth/refresh`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token: currentRefresh }),
    });
    // If logout happened while refresh was in flight, never resurrect cleared tokens
    if (authSessionEpoch !== startEpoch) {
      return false;
    }
    if (res.status === 429 || res.status >= 500) {
      // The session may still be valid: an outage must not sign everyone out
      return false;
    }
    if (!res.ok) {
      clearTokens();
      dispatchSessionExpired();
      return false;
    }
    const pair: TokenPairResponse = await res.json();
    if (authSessionEpoch !== startEpoch) {
      return false;
    }
    setTokens(pair);
    broadcastAuthEvent('refreshed');
    return true;
  } catch {
    return false;
  }
}

async function tryRefreshToken(failedAccessToken: string | null): Promise<boolean> {
  if (inflightRefresh) {
    return inflightRefresh;
  }

  const initialRefresh = getRefreshToken();
  if (!initialRefresh) {
    return false;
  }
  const startEpoch = authSessionEpoch;

  const runner = async (): Promise<boolean> => {
    const navLocks = typeof navigator !== 'undefined' ? navigator.locks : undefined;
    if (navLocks && typeof navLocks.request === 'function') {
      return navLocks.request(AUTH_REFRESH_LOCK_NAME, async () =>
        executeRefreshLocked(initialRefresh, failedAccessToken, startEpoch)
      );
    }
    return executeRefreshLocked(initialRefresh, failedAccessToken, startEpoch);
  };

  inflightRefresh = runner().finally(() => {
    inflightRefresh = null;
  });
  return inflightRefresh;
}

interface ErrorBody {
  error?: { message?: string; code?: string };
  detail?: string | Array<{ loc?: Array<string | number>; msg?: string }>;
}

function describeErrorBody(body: ErrorBody): string | null {
  if (Array.isArray(body?.detail)) {
    // Field errors, e.g. "password: String should have at least 10 characters"
    return body.detail
      .map(({ loc, msg }) => [loc?.slice(1).join('.'), msg].filter(Boolean).join(': '))
      .join('; ');
  }
  return body?.error?.message ?? (typeof body?.detail === 'string' ? body.detail : null);
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  retryOnAuth = true
): Promise<T> {
  const token = getAccessToken();
  const headers = new Headers(options.headers || {});
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (token) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === 'AbortError') throw cause;
    throw new ApiError(0, 'Network request failed', 'network_error');
  }

  if (
    res.status === 401 &&
    retryOnAuth &&
    !isNonRefreshableAuthPath(path) &&
    getRefreshToken()
  ) {
    const refreshed = await tryRefreshToken(token);
    if (refreshed) {
      // Retry each original request AT MOST ONCE (retryOnAuth = false)
      return apiRequest<T>(path, options, false);
    }
  }

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    let code = 'api_error';
    let detail: string | null = null;
    try {
      const errBody = await res.json();
      if (errBody?.error?.message) {
        code = errBody.error.code || code;
      }
      detail = describeErrorBody(errBody);
      message = detail ?? message;
    } catch {
      // keep default
    }
    throw new ApiError(res.status, message, code, detail);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return res.json() as Promise<T>;
}

export { AUTH_CHANNEL_NAME, AUTH_EXPIRED_EVENT };
