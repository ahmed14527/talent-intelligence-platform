import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AuthProvider } from '../context/AuthContext';
import { ThemeProvider } from '../context/ThemeContext';
import { LoginPage } from '../pages/LoginPage';
import { EmptyState, ErrorAlert } from '../components/StateViews';

describe('Talent Intelligence Dashboard Components & Auth Flow', () => {
  beforeEach(() => {
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it('renders ErrorAlert and triggers retry callback', () => {
    const onRetry = vi.fn();
    render(<ErrorAlert message="API unreachable" onRetry={onRetry} />);
    expect(screen.getByRole('alert')).toHaveTextContent('API unreachable');
    fireEvent.click(screen.getByText('Retry'));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it('renders EmptyState with title and description', () => {
    render(<EmptyState title="No matches" description="Run scoring first." />);
    expect(screen.getByText('No matches')).toBeInTheDocument();
    expect(screen.getByText('Run scoring first.')).toBeInTheDocument();
  });

  it('switches between Sign In and Register Org modes and calls login API', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          access_token: 'tok-a',
          refresh_token: 'tok-r',
          token_type: 'bearer',
          expires_in: 1800,
          user_id: 'u1',
          organization_id: 'o1',
          organization_name: 'Acme',
          role: 'owner',
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    ).mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          user_id: 'u1',
          email: 'owner@acme.ai',
          full_name: 'Alice',
          organization_id: 'o1',
          organization_name: 'Acme',
          role: 'owner',
          permissions: ['candidates:read'],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );

    const qc = new QueryClient();
    render(
      <ThemeProvider>
        <QueryClientProvider client={qc}>
          <AuthProvider>
            <MemoryRouter>
              <LoginPage />
            </MemoryRouter>
          </AuthProvider>
        </QueryClientProvider>
      </ThemeProvider>
    );

    expect(screen.getByText('Talent Intelligence Platform')).toBeInTheDocument();
    fireEvent.click(screen.getByText('Register Org'));
    expect(screen.getByPlaceholderText('Acme AI Recruiting')).toBeInTheDocument();

    fireEvent.click(screen.getAllByText('Sign In')[0]);
    fireEvent.change(screen.getByPlaceholderText('you@company.com'), {
      target: { value: 'owner@acme.ai' },
    });
    fireEvent.change(screen.getByPlaceholderText('••••••••••••'), {
      target: { value: 'StrongPassword!123' },
    });
    const signInButtons = screen.getAllByRole('button', { name: /^Sign In$/ });
    fireEvent.click(signInButtons[signInButtons.length - 1]);

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(localStorage.getItem('tip_access_token')).toBe('tok-a');
  });
});
