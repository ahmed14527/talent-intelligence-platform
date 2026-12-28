import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppRoutes } from '../App';
import { __resetRefreshStateForTests, apiRequest, ApiError } from '../api/client';
import { AuthProvider } from '../context/AuthContext';
import { ThemeProvider } from '../context/ThemeContext';
import { I18nProvider } from '../i18n/I18nContext';
import { ar } from '../i18n/ar';
import { en } from '../i18n/en';
import { splitList } from '../lib/splitList';

type Handler = (init?: RequestInit) => Response;
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

const OWNER = {
  user_id: 'u1',
  email: 'owner@acme.ai',
  full_name: 'Alice',
  organization_id: 'o1',
  organization_name: 'Acme',
  role: 'owner',
  permissions: ['candidates:read', 'candidates:delete', 'jobs:read', 'ml:read', 'ml:manage', 'members:manage'],
  platform_permissions: [],
};
const CANDIDATE = {
  id: 'c1',
  full_name: 'Jane Roe',
  current_role: 'Engineer',
  years_experience: 4,
  summary: '',
  version: 1,
  is_anonymized: false,
  skills: [],
  experiences: [],
  education: [],
};

let calls: string[] = [];

/** Routes are matched by "METHOD /path" prefix; anything else is a 404. */
function mockApi(routes: Record<string, Handler>) {
  calls = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const key = `${init?.method ?? 'GET'} ${String(input).replace('/api/v1', '')}`;
      calls.push(key);
      const match = Object.keys(routes).find((route) => key.startsWith(route));
      return match ? routes[match](init) : json({ error: { message: 'Not found', code: 'not_found' } }, 404);
    })
  );
}

function renderApp(path: string, queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  localStorage.setItem('tip_access_token', 'a');
  localStorage.setItem('tip_refresh_token', 'r');
  render(
    <I18nProvider>
      <ThemeProvider>
        <QueryClientProvider client={queryClient}>
          <AuthProvider>
            <MemoryRouter initialEntries={[path]}>
              <AppRoutes />
            </MemoryRouter>
          </AuthProvider>
        </QueryClientProvider>
      </ThemeProvider>
    </I18nProvider>
  );
  return queryClient;
}

beforeEach(() => {
  localStorage.clear();
  __resetRefreshStateForTests();
  vi.unstubAllGlobals();
});

describe('session handling', () => {
  it('keeps the session and offers a retry when the API is down at startup', async () => {
    let healthy = false;
    mockApi({
      'GET /auth/me': () => (healthy ? json(OWNER) : json({}, 503)),
      'GET /candidates': () => json({ items: [], total: 0 }),
    });
    renderApp('/candidates');
    expect(await screen.findByRole('alert')).toHaveTextContent('temporarily unavailable');
    expect(localStorage.getItem('tip_refresh_token')).toBe('r');
    healthy = true;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByRole('heading', { name: 'Candidates' })).toBeInTheDocument();
  });

  it.each([429, 503])('does not sign the user out when token refresh returns %i', async (status) => {
    localStorage.setItem('tip_access_token', 'expired');
    localStorage.setItem('tip_refresh_token', 'r');
    mockApi({ 'POST /auth/refresh': () => json({}, status), 'GET /jobs': () => json({}, 401) });
    await expect(apiRequest('/jobs')).rejects.toBeInstanceOf(ApiError);
    expect(localStorage.getItem('tip_refresh_token')).toBe('r');
  });

  it('drops all cached tenant data on sign out', async () => {
    mockApi({
      'GET /auth/me': () => json(OWNER),
      'GET /candidates': () => json({ items: [CANDIDATE], total: 1 }),
      'POST /auth/logout': () => json({ message: 'ok' }),
    });
    const queryClient = renderApp('/candidates');
    expect(await screen.findByText('Jane Roe')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
    expect(await screen.findByLabelText('Work Email')).toBeInTheDocument();
    expect(JSON.stringify(queryClient.getQueryCache().getAll().map((q) => q.state.data))).not.toContain('Jane Roe');
  });
});

describe('errors', () => {
  it('turns field errors into a readable message', async () => {
    mockApi({
      'POST /x': () => json({ detail: [{ loc: ['body', 'password'], msg: 'Too short' }], error: { code: 'v' } }, 422),
    });
    await expect(apiRequest('/x', { method: 'POST' })).rejects.toMatchObject({ detail: 'password: Too short' });
  });

  it('reports an unreachable server as a typed network error', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(apiRequest('/x')).rejects.toMatchObject({ status: 0, code: 'network_error' });
  });
});

describe('localization', () => {
  it('translates every message with the same placeholders', () => {
    const placeholders = (text: string) => (text.match(/\{\w+\}/g) ?? []).sort();
    for (const key of Object.keys(en) as Array<keyof typeof en>) {
      expect(ar[key].trim(), key).not.toBe('');
      expect(placeholders(ar[key]), key).toEqual(placeholders(en[key]));
    }
  });

  it('switches to Arabic, right-to-left, and remembers it', async () => {
    mockApi({ 'GET /auth/me': () => json(OWNER), 'GET /candidates': () => json({ items: [], total: 0 }) });
    renderApp('/candidates');
    fireEvent.click(await screen.findByRole('button', { name: 'العربية' }));
    expect(await screen.findByRole('heading', { name: 'المرشحون' })).toBeInTheDocument();
    expect(document.documentElement).toHaveAttribute('dir', 'rtl');
    expect(document.documentElement).toHaveAttribute('lang', 'ar');
    expect(localStorage.getItem('tip_locale')).toBe('ar');
    fireEvent.click(screen.getByRole('button', { name: 'English' }));
    expect(document.documentElement).toHaveAttribute('dir', 'ltr');
  });

  it('splits pasted skills on Arabic and Latin separators without duplicates', () => {
    expect(splitList('Python، SQL; python,\n Docker • ')).toEqual(['Python', 'SQL', 'Docker']);
  });
});

describe('permissions', () => {
  it('explains missing access without calling the API', async () => {
    mockApi({ 'GET /auth/me': () => json({ ...OWNER, role: 'viewer', permissions: ['candidates:read'] }) });
    renderApp('/ml/models');
    expect(await screen.findByText('No access')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Model Versions' })).toBeNull();
    expect(calls.some((c) => c.includes('/ml/models'))).toBe(false);
  });

  it('offers model promotion to platform admins only, never to organization owners', async () => {
    const model = {
      model_name: 'matching',
      version: 'v2',
      stage: 'experimental',
      artifact_checksum_sha256: 'ab',
      metrics: {},
    };
    mockApi({ 'GET /auth/me': () => json(OWNER), 'GET /ml/models': () => json({ items: [model], total: 1 }) });
    renderApp('/ml/models');
    expect(await screen.findByText('matching:v2')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Promote to Production' })).toBeNull();
  });
});

describe('pages', () => {
  it('asks for confirmation before anonymizing', async () => {
    mockApi({
      'GET /auth/me': () => json(OWNER),
      'GET /candidates/c1': () => json(CANDIDATE),
      'DELETE /candidates/c1': () => json({ message: 'ok' }),
    });
    renderApp('/candidates/c1');
    fireEvent.click(await screen.findByRole('button', { name: 'Anonymize' }));
    const dialog = screen.getByRole('dialog', { name: 'Anonymize this candidate?' });
    expect(calls.some((c) => c.startsWith('DELETE'))).toBe(false);
    fireEvent.click(within(dialog).getByRole('button', { name: 'Anonymize' }));
    await waitFor(() => expect(calls.some((c) => c.startsWith('DELETE'))).toBe(true));
  });

  it('renders monitoring when the remote inference service omits cache statistics', async () => {
    mockApi({
      'GET /auth/me': () => json(OWNER),
      'GET /ml/metrics': () =>
        json({
          total_inferences_logged: 3,
          latency_ms: { p50: 1, p95: 2, p99: 3 },
          drift_report: null,
          recent_inferences: [],
        }),
      'GET /ml/health': () => json({ ready: true, device: 'cpu', mode: 'remote' }),
    });
    renderApp('/ml/monitoring');
    expect(await screen.findByText('CPU')).toBeInTheDocument();
  });

  it('invites members through invitations and shows the one-time link when no email was sent', async () => {
    mockApi({
      'GET /auth/me': () => json(OWNER),
      'GET /organizations/current': () => json({ id: 'o1', name: 'Acme', slug: 'acme', data_retention_days: 365 }),
      'GET /organizations/members': () => json([]),
      'GET /organizations/invitations': () => json([]),
      'POST /organizations/invitations': (init) => {
        expect(JSON.parse(String(init?.body))).toEqual({ email: 'new@acme.ai', role: 'recruiter' });
        return json({ id: 'i1', invited_email: 'new@acme.ai', invitation_token: 'tok/1', email_delivered: false }, 201);
      },
    });
    renderApp('/settings');
    fireEvent.change(await screen.findByLabelText('Email to invite'), { target: { value: 'new@acme.ai' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send Invitation' }));
    expect(await screen.findByText(/\/invite#token=tok%2F1$/)).toBeInTheDocument();
  });

  it('accepts an invitation as a new user', async () => {
    let joined = false;
    mockApi({
      'POST /organizations/invitations/register': (init) => {
        expect(JSON.parse(String(init?.body)).token).toBe('secret-token');
        joined = true;
        return json({ access_token: 'n', refresh_token: 'm' }, 201);
      },
      'GET /auth/me': () => (joined ? json(OWNER) : json({}, 401)),
      'POST /auth/refresh': () => json({}, 401),
    });
    renderApp('/invite#token=secret-token');
    fireEvent.change(await screen.findByLabelText('Full Name'), { target: { value: 'New Person' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'LongPassword!1' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Create account and join' }));
    });
    await waitFor(() => expect(localStorage.getItem('tip_access_token')).toBe('n'));
  });
});
