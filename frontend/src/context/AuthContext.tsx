import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import {
  ApiError,
  AUTH_CHANNEL_NAME,
  AUTH_EXPIRED_EVENT,
  apiRequest,
  clearTokens,
  getAccessToken,
  getRefreshToken,
  setTokens,
} from '../api/client';
import type { CurrentUser, TokenPairResponse } from '../types/api';

interface AuthContextValue {
  user: CurrentUser | null;
  loading: boolean;
  /** Set when the session could not be checked (outage), as opposed to being signed out. */
  loadError: unknown;
  reload: () => Promise<void>;
  login: (email: string, password: string) => Promise<void>;
  register: (payload: {
    email: string;
    password: string;
    full_name: string;
    organization_name: string;
  }) => Promise<void>;
  joinWithInvitation: (payload: { token: string; full_name: string; password: string }) => Promise<void>;
  logout: () => Promise<void>;
  hasPermission: (perm: string) => boolean;
  hasPlatformPermission: (perm: string) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const queryClient = useQueryClient();
  const [user, setUserState] = useState<CurrentUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<unknown>(null);
  const identity = useRef<string | null>(null);

  const setUser = useCallback(
    (next: CurrentUser | null) => {
      const nextIdentity = next ? `${next.user_id}:${next.organization_id}` : null;
      if (identity.current !== null && identity.current !== nextIdentity) {
        // Never show one account's cached data to the next one on this browser
        queryClient.clear();
      }
      identity.current = nextIdentity;
      setUserState(next);
    },
    [queryClient]
  );

  const loadMe = useCallback(async () => {
    setLoadError(null);
    // Without a user yet, stay in the loading state so a retry is not mistaken for being signed out
    if (identity.current === null) setLoading(true);
    if (!getAccessToken()) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      setUser(await apiRequest<CurrentUser>('/auth/me'));
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        clearTokens();
        setUser(null);
      } else {
        // Outage or rate limit: keep the tokens and let the user retry
        setLoadError(err);
      }
    } finally {
      setLoading(false);
    }
  }, [setUser]);

  useEffect(() => {
    void loadMe();

    const onExpired = () => setUser(null);
    window.addEventListener(AUTH_EXPIRED_EVENT, onExpired);

    let channel: BroadcastChannel | null = null;
    if (typeof BroadcastChannel !== 'undefined') {
      channel = new BroadcastChannel(AUTH_CHANNEL_NAME);
      channel.onmessage = (evt: MessageEvent<{ type?: string }>) => {
        if (evt.data?.type === 'cleared') {
          setUser(null);
        } else if (evt.data?.type === 'switched') {
          void loadMe();
        }
      };
    }

    return () => {
      window.removeEventListener(AUTH_EXPIRED_EVENT, onExpired);
      channel?.close();
    };
  }, [loadMe, setUser]);

  const login = async (email: string, password: string) => {
    const pair = await apiRequest<TokenPairResponse>(
      '/auth/login',
      { method: 'POST', body: JSON.stringify({ email, password }) },
      false
    );
    setTokens(pair, 'switched');
    await loadMe();
  };

  const register = async (payload: {
    email: string;
    password: string;
    full_name: string;
    organization_name: string;
  }) => {
    const pair = await apiRequest<TokenPairResponse>(
      '/auth/register',
      { method: 'POST', body: JSON.stringify(payload) },
      false
    );
    setTokens(pair, 'switched');
    await loadMe();
  };

  const joinWithInvitation = async (payload: { token: string; full_name: string; password: string }) => {
    const pair = await apiRequest<TokenPairResponse>(
      '/organizations/invitations/register',
      { method: 'POST', body: JSON.stringify(payload) },
      false
    );
    setTokens(pair, 'switched');
    await loadMe();
  };

  const logout = async () => {
    const refresh = getRefreshToken();
    try {
      if (refresh) {
        await apiRequest(
          '/auth/logout',
          {
            method: 'POST',
            body: JSON.stringify({ refresh_token: refresh }),
          },
          false
        );
      }
    } catch {
      // ignore logout error
    } finally {
      clearTokens();
      setUser(null);
    }
  };

  const hasPermission = (perm: string) => Boolean(user?.permissions.includes(perm));
  const hasPlatformPermission = (perm: string) => Boolean(user?.platform_permissions?.includes(perm));

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        loadError,
        reload: loadMe,
        login,
        register,
        joinWithInvitation,
        logout,
        hasPermission,
        hasPlatformPermission,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
