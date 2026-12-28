import React, { useEffect, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { useLocation, useNavigate } from 'react-router-dom';
import { apiRequest } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { Field } from '../components/Field';
import { LanguageToggle } from '../components/LanguageToggle';
import { ErrorAlert, LoadingSkeleton, SuccessMessage } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

function readToken(hash: string, state: unknown): string {
  return (
    new URLSearchParams(hash.replace(/^#/, '')).get('token') ??
    (state as { inviteToken?: string } | null)?.inviteToken ??
    ''
  );
}

/** The token travels in the URL fragment, which browsers never send to servers or log. */
export const InvitePage: React.FC = () => {
  const { user, loading, joinWithInvitation, logout } = useAuth();
  const { t, errorText } = useI18n();
  const navigate = useNavigate();
  const location = useLocation();
  const [token] = useState(() => readToken(location.hash, location.state));
  const [fullName, setFullName] = useState('');
  const [password, setPassword] = useState('');

  useEffect(() => {
    // Keep the secret out of the address bar, history, and screenshots
    if (window.location.hash) window.history.replaceState(null, '', window.location.pathname);
  }, []);

  const joinMutation = useMutation({
    mutationFn: () => joinWithInvitation({ token, full_name: fullName, password }),
    onSuccess: () => navigate('/', { replace: true }),
  });
  const acceptMutation = useMutation({
    mutationFn: () =>
      apiRequest('/organizations/invitations/accept', { method: 'POST', body: JSON.stringify({ token }) }),
  });
  const error = joinMutation.error ?? acceptMutation.error;

  let content: React.ReactNode;
  if (!token) {
    content = <ErrorAlert message={t('invite.missing')} />;
  } else if (loading) {
    content = <LoadingSkeleton rows={2} />;
  } else if (acceptMutation.isSuccess) {
    content = (
      <>
        <SuccessMessage>{t('invite.accepted')}</SuccessMessage>
        <button
          type="button"
          className="btn-primary w-full"
          onClick={() => void logout().then(() => navigate('/login', { replace: true }))}
        >
          {t('invite.signInAgain')}
        </button>
      </>
    );
  } else if (user && !joinMutation.isPending) {
    content = (
      <>
        <p className="text-sm">{t('invite.acceptAs', { email: user.email })}</p>
        <button
          type="button"
          className="btn-primary w-full"
          disabled={acceptMutation.isPending}
          onClick={() => acceptMutation.mutate()}
        >
          {t('invite.accept')}
        </button>
      </>
    );
  } else {
    content = (
      <>
        <p className="text-muted text-sm">{t('invite.newAccount')}</p>
        <form
          className="space-y-4"
          onSubmit={(e) => {
            e.preventDefault();
            joinMutation.mutate();
          }}
        >
          <Field label={t('login.fullName')}>
            {(field) => (
              <input
                {...field}
                required
                minLength={2}
                maxLength={200}
                autoComplete="name"
                className="input-field"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
              />
            )}
          </Field>
          <Field label={t('login.password')} hint={t('login.passwordHint')}>
            {(field) => (
              <input
                {...field}
                type="password"
                dir="ltr"
                required
                minLength={10}
                maxLength={128}
                autoComplete="new-password"
                className="input-field"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            )}
          </Field>
          <button type="submit" className="btn-primary w-full" disabled={joinMutation.isPending}>
            {t(joinMutation.isPending ? 'login.wait' : 'invite.submit')}
          </button>
        </form>
        <button
          type="button"
          className="btn-secondary w-full"
          onClick={() => navigate('/login', { state: { inviteToken: token } })}
        >
          {t('invite.haveAccount')}
        </button>
      </>
    );
  }

  return (
    <main className="flex min-h-screen items-center justify-center bg-slate-100 p-4 dark:bg-slate-950">
      <div className="card w-full max-w-md space-y-5 p-8">
        <div className="flex items-center justify-between gap-3">
          <h1 className="text-xl font-bold">{t('invite.title')}</h1>
          <LanguageToggle />
        </div>
        {Boolean(error) && <ErrorAlert message={errorText(error)} />}
        {content}
      </div>
    </main>
  );
};
