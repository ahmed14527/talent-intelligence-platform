import React, { createContext, useContext, useEffect, useState } from 'react';
import {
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
  login: (email: string, password: string) => Promise<void>;
  register: (payload: {
    email: string;
    password: string;
    full_name: string;
    organization_name: string;
  }) => Promise<void>;
  logout: () => Promise<void>;
  hasPermission: (perm: string) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<CurrentUser | null>(null);
  const [loading, setLoading] = useState(true);

  const loadMe = async () => {
    if (!getAccessToken()) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const me = await apiRequest<CurrentUser>('/auth/me');
      setUser(me);
    } catch {
      clearTokens();
      setUser(null);
    } finally {
      setLoading(false);
    }
  };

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
  }, []);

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

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout, hasPermission }}>
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
