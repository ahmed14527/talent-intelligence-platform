import React from 'react';
import { AlertTriangle, CheckCircle2, Inbox, Info } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

export const LoadingSkeleton: React.FC<{ rows?: number }> = ({ rows = 4 }) => {
  const { t } = useI18n();
  return (
    <div className="space-y-3" role="status">
      <span className="sr-only">{t('common.loading')}</span>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="h-12 animate-pulse rounded-lg bg-slate-200 dark:bg-slate-800" />
      ))}
    </div>
  );
};

export const ErrorAlert: React.FC<{ message: string; onRetry?: () => void }> = ({ message, onRetry }) => {
  const { t } = useI18n();
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-4 rounded-xl border border-rose-200 bg-rose-50 p-4 text-rose-800 dark:border-rose-900/60 dark:bg-rose-950/40 dark:text-rose-200"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle aria-hidden className="mt-0.5 h-5 w-5 shrink-0" />
        <div className="text-sm">{message}</div>
      </div>
      {onRetry && (
        <button type="button" onClick={onRetry} className="btn-secondary text-xs">
          {t('common.retry')}
        </button>
      )}
    </div>
  );
};

/** Announces the outcome of an action to screen readers as well as showing it. */
export const SuccessMessage: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div role="status">
    {children && (
      <div className="flex items-start gap-3 rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200">
        <CheckCircle2 aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
        <div className="min-w-0">{children}</div>
      </div>
    )}
  </div>
);

export const Notice: React.FC<{ children: React.ReactNode; tone?: 'info' | 'warning' }> = ({
  children,
  tone = 'info',
}) => (
  <div
    className={`flex items-start gap-2 rounded-xl border p-3 text-xs ${
      tone === 'warning'
        ? 'border-amber-300 bg-amber-50 text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200'
        : 'border-indigo-200 bg-indigo-50 text-indigo-900 dark:border-indigo-900 dark:bg-indigo-950/40 dark:text-indigo-200'
    }`}
  >
    <Info aria-hidden className="mt-0.5 h-4 w-4 shrink-0" />
    <div className="min-w-0">{children}</div>
  </div>
);

export const EmptyState: React.FC<{ title: string; description: string; action?: React.ReactNode }> = ({
  title,
  description,
  action,
}) => (
  <div className="card flex flex-col items-center justify-center py-12 text-center">
    <Inbox aria-hidden className="mb-3 h-10 w-10 text-slate-400" />
    <h2 className="text-base font-semibold">{title}</h2>
    <p className="text-muted mt-1 max-w-md text-sm">{description}</p>
    {action && <div className="mt-4">{action}</div>}
  </div>
);

export const PageHeader: React.FC<{ title: string; subtitle?: string; action?: React.ReactNode }> = ({
  title,
  subtitle,
  action,
}) => (
  <div className="flex flex-wrap items-center justify-between gap-4">
    <div>
      <h1 className="text-2xl font-bold">{title}</h1>
      {subtitle && <p className="text-muted text-sm">{subtitle}</p>}
    </div>
    {action}
  </div>
);
