import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AUTH_EXPIRED_EVENT,
  ApiError,
  __resetRefreshStateForTests,
  apiRequest,
  clearTokens,
  getAccessToken,
  getRefreshToken,
  setTokens,
} from '../api/client';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('F-07 Single-Flight JWT Refresh & Cross-Tab Coordination', () => {
  beforeEach(() => {
    localStorage.clear();
    __resetRefreshStateForTests();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    Object.defineProperty(navigator, 'locks', {
      configurable: true,
      value: undefined,
    });
  });

  it('deduplicates 10 concurrent 401 responses into exactly one refresh request', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'refresh-1' });

    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/auth/refresh')) {
        refreshCalls += 1;
        await new Promise((r) => setTimeout(r, 25));
        return jsonResponse({
          access_token: 'fresh-access',
          refresh_token: 'refresh-2',
          expires_in: 1800,
        });
      }
      const auth = new Headers(init?.headers).get('Authorization');
      if (auth === 'Bearer expired-access') {
        return jsonResponse({ error: { message: 'Expired' } }, 401);
      }
      if (auth === 'Bearer fresh-access') {
        return jsonResponse({ ok: true, path: url }, 200);
      }
      return jsonResponse({ error: { message: 'Unexpected token' } }, 401);
    });
    vi.stubGlobal('fetch', fetchMock);

    const results = await Promise.all(
      Array.from({ length: 10 }, (_, idx) => apiRequest<{ ok: boolean }>(`/candidates?p=${idx}`))
    );

    expect(refreshCalls).toBe(1);
    expect(results).toHaveLength(10);
    expect(results.every((r) => r.ok)).toBe(true);
    expect(getAccessToken()).toBe('fresh-access');
    expect(getRefreshToken()).toBe('refresh-2');
  });

  it('retries each request at most once and does not loop on persistent 401', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'refresh-1' });

    let endpointCalls = 0;
    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/auth/refresh')) {
        refreshCalls += 1;
        return jsonResponse({ access_token: 'still-bad', refresh_token: 'refresh-2' });
      }
      endpointCalls += 1;
      return jsonResponse({ error: { message: 'Still unauthorized' } }, 401);
    });
    vi.stubGlobal('fetch', fetchMock);

    await expect(apiRequest('/jobs')).rejects.toThrow(ApiError);
    expect(refreshCalls).toBe(1);
    expect(endpointCalls).toBe(2); // Initial attempt + 1 retry max
  });

  it('clears tokens and dispatches single expiry event on failed refresh without looping', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'revoked-refresh' });

    let expiredEvents = 0;
    const listener = () => {
      expiredEvents += 1;
    };
    window.addEventListener(AUTH_EXPIRED_EVENT, listener);

    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/auth/refresh')) {
        refreshCalls += 1;
        return jsonResponse({ error: { message: 'Revoked' } }, 401);
      }
      return jsonResponse({ error: { message: 'Expired' } }, 401);
    });
    vi.stubGlobal('fetch', fetchMock);

    const outcomes = await Promise.allSettled([
      apiRequest('/candidates'),
      apiRequest('/jobs'),
      apiRequest('/ml/models'),
    ]);

    window.removeEventListener(AUTH_EXPIRED_EVENT, listener);
    expect(outcomes.every((o) => o.status === 'rejected')).toBe(true);
    expect(refreshCalls).toBe(1);
    expect(expiredEvents).toBe(1);
    expect(getAccessToken()).toBeNull();
    expect(getRefreshToken()).toBeNull();
  });

  it('does not resurrect tokens if user logs out while refresh is in flight', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'refresh-1' });

    let resolveRefresh!: (resp: Response) => void;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/auth/refresh')) {
        return new Promise<Response>((resolve) => {
          resolveRefresh = resolve;
        });
      }
      return jsonResponse({ error: { message: 'Expired' } }, 401);
    });
    vi.stubGlobal('fetch', fetchMock);

    const pendingReq = apiRequest('/candidates');
    await new Promise((r) => setTimeout(r, 10));

    // User logs out while refresh request is still pending
    clearTokens();
    resolveRefresh(jsonResponse({ access_token: 'stale-new', refresh_token: 'stale-ref' }));

    await expect(pendingReq).rejects.toThrow(ApiError);
    expect(getAccessToken()).toBeNull();
    expect(getRefreshToken()).toBeNull();
  });

  it('never attempts refresh when auth endpoints themselves return 401', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'refresh-1' });

    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/auth/refresh')) {
        refreshCalls += 1;
      }
      return jsonResponse({ error: { message: 'Bad credentials' } }, 401);
    });
    vi.stubGlobal('fetch', fetchMock);

    await expect(apiRequest('/auth/login', { method: 'POST', body: '{}' })).rejects.toThrow(ApiError);
    expect(refreshCalls).toBe(0);
  });

  it('reuses token already rotated by another tab when acquiring Web Lock', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'refresh-1' });

    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/auth/refresh')) {
        refreshCalls += 1;
        return jsonResponse({ access_token: 'should-not-happen', refresh_token: 'refresh-x' });
      }
      const auth = new Headers(init?.headers).get('Authorization');
      if (auth === 'Bearer expired-access') {
        return jsonResponse({ error: { message: 'Expired' } }, 401);
      }
      return jsonResponse({ ok: true, token: auth }, 200);
    });
    vi.stubGlobal('fetch', fetchMock);

    // Simulate another tab holding the Web Lock and rotating tokens before releasing the lock
    Object.defineProperty(navigator, 'locks', {
      configurable: true,
      value: {
        request: async (_name: string, cb: () => Promise<boolean>) => {
          setTokens({ access_token: 'rotated-by-tab-2', refresh_token: 'refresh-from-tab-2' });
          return cb();
        },
      },
    });

    const res = await apiRequest<{ ok: boolean; token: string }>('/organizations/overview');
    expect(refreshCalls).toBe(0);
    expect(res.ok).toBe(true);
    expect(res.token).toBe('Bearer rotated-by-tab-2');
  });

  it('skips redundant refresh when another tab rotated tokens before a staggered 401 returned', async () => {
    setTokens({ access_token: 'expired-access', refresh_token: 'refresh-1' });

    let refreshCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/auth/refresh')) {
        refreshCalls += 1;
        return jsonResponse({ access_token: 'redundant-should-not-happen', refresh_token: 'refresh-3' });
      }
      const auth = new Headers(init?.headers).get('Authorization');
      if (auth === 'Bearer expired-access') {
        // While this request was in-flight, another tab ALREADY rotated both tokens in localStorage
        setTokens({ access_token: 'already-fresh-access', refresh_token: 'refresh-2' });
        return jsonResponse({ error: { message: 'Expired' } }, 401);
      }
      return jsonResponse({ ok: true, token: auth }, 200);
    });
    vi.stubGlobal('fetch', fetchMock);

    const res = await apiRequest<{ ok: boolean; token: string }>('/candidates');
    expect(refreshCalls).toBe(0);
    expect(res.ok).toBe(true);
    expect(res.token).toBe('Bearer already-fresh-access');
  });
});
