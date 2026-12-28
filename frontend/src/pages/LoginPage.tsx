import React, { useState } from 'react';
import { BarChart3 } from 'lucide-react';
import { useLocation, useNavigate } from 'react-router-dom';
import { ApiError } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { Field } from '../components/Field';
import { LanguageToggle } from '../components/LanguageToggle';
import { ErrorAlert, Notice } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

export const LoginPage: React.FC = () => {
  const { login, register } = useAuth();
  const { t, errorText } = useI18n();
  const navigate = useNavigate();
  const location = useLocation();
  const inviteToken = (location.state as { inviteToken?: string } | null)?.inviteToken;
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [orgName, setOrgName] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (mode === 'login') {
        await login(email, password);
      } else {
        await register({ email, password, full_name: fullName, organization_name: orgName });
      }
      if (inviteToken) navigate('/invite', { replace: true, state: { inviteToken } });
      else navigate('/', { replace: true });
    } catch (err) {
      setError(
        mode === 'login' && err instanceof ApiError && err.status === 401
          ? t('login.badCredentials')
          : errorText(err)
      );
    } finally {
      setSubmitting(false);
    }
  };

  const modeButton = (value: 'login' | 'register', label: string) => (
    <button
      type="button"
      aria-pressed={mode === value}
      onClick={() => {
        setMode(value);
        setError(null);
      }}
      className={`rounded-md py-1.5 font-medium transition ${
        mode === value ? 'bg-white shadow-sm dark:bg-slate-900' : 'text-slate-600 dark:text-slate-300'
      }`}
    >
      {label}
    </button>
  );

  return (
    <main className="flex min-h-screen items-center justify-center bg-slate-100 p-4 dark:bg-slate-950">
      <div className="card w-full max-w-md space-y-6 p-8">
        <div className="flex justify-end">
          <LanguageToggle />
        </div>
        <div className="text-center">
          <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-brand-600 text-white">
            <BarChart3 aria-hidden className="h-6 w-6" />
          </div>
          <h1 className="text-xl font-bold">{t('app.name')}</h1>
          <p className="text-muted mt-1 text-sm">
            {t(mode === 'login' ? 'login.subtitleLogin' : 'login.subtitleRegister')}
          </p>
        </div>

        <div
          role="group"
          aria-label={t('login.mode')}
          className="grid grid-cols-2 rounded-lg bg-slate-100 p-1 text-sm dark:bg-slate-800"
        >
          {modeButton('login', t('login.signIn'))}
          {modeButton('register', t('login.registerOrg'))}
        </div>

        {inviteToken && <Notice>{t('login.invitePending')}</Notice>}
        {error && <ErrorAlert message={error} />}

        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4">
          {mode === 'register' && (
            <>
              <Field label={t('login.fullName')}>
                {(field) => (
                  <input
                    {...field}
                    className="input-field"
                    required
                    minLength={2}
                    maxLength={200}
                    autoComplete="name"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Ada Lovelace"
                  />
                )}
              </Field>
              <Field label={t('login.orgName')}>
                {(field) => (
                  <input
                    {...field}
                    className="input-field"
                    required
                    minLength={2}
                    maxLength={200}
                    autoComplete="organization"
                    value={orgName}
                    onChange={(e) => setOrgName(e.target.value)}
                    placeholder="Acme AI Recruiting"
                  />
                )}
              </Field>
            </>
          )}
          <Field label={t('login.email')}>
            {(field) => (
              <input
                {...field}
                type="email"
                dir="ltr"
                className="input-field"
                required
                autoComplete="username"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@company.com"
              />
            )}
          </Field>
          <Field label={t('login.password')} hint={mode === 'register' ? t('login.passwordHint') : undefined}>
            {(field) => (
              <input
                {...field}
                type="password"
                dir="ltr"
                className="input-field"
                required
                minLength={mode === 'register' ? 10 : 1}
                maxLength={128}
                autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••••••"
              />
            )}
          </Field>
          <button type="submit" disabled={submitting} className="btn-primary w-full">
            {submitting ? t('login.wait') : t(mode === 'login' ? 'login.signIn' : 'login.create')}
          </button>
        </form>
      </div>
    </main>
  );
};
