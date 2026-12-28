import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import type { RegisteredModel } from '../types/api';
import { ConfirmDialog } from '../components/Modal';
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, SuccessMessage } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useI18n } from '../i18n/I18nContext';

const nameOf = (m: RegisteredModel) => `${m.model_name}:${m.version}`;

export const ModelVersionsPage: React.FC = () => {
  const qc = useQueryClient();
  const { t, errorText } = useI18n();
  const { hasPlatformPermission } = useAuth();
  const [target, setTarget] = useState<RegisteredModel | null>(null);
  const [promoted, setPromoted] = useState<string | null>(null);
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['ml-models'],
    queryFn: () => apiRequest<{ items: RegisteredModel[]; total: number }>('/ml/models'),
  });

  const promoteMutation = useMutation({
    mutationFn: (m: RegisteredModel) =>
      apiRequest('/ml/models/promote', {
        method: 'POST',
        body: JSON.stringify({ model_name: m.model_name, version: m.version }),
      }),
    onSuccess: (_res, m) => {
      setTarget(null);
      setPromoted(nameOf(m));
      void qc.invalidateQueries({ queryKey: ['ml-models'] });
    },
  });

  if (isLoading) return <LoadingSkeleton rows={4} />;
  if (error) return <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />;

  return (
    <div className="space-y-6">
      <PageHeader title={t('models.title')} subtitle={t('models.subtitle')} />
      <SuccessMessage>{promoted && t('models.promoted', { model: promoted })}</SuccessMessage>

      {!data || data.items.length === 0 ? (
        <EmptyState title={t('models.emptyTitle')} description={t('models.emptyBody')} />
      ) : (
        <ul className="grid gap-4 md:grid-cols-2">
          {data.items.map((m) => (
            <li key={nameOf(m)} className="card min-w-0 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <h2 className="text-base font-bold" dir="ltr">
                    {nameOf(m)}
                  </h2>
                  <p className="text-muted break-words text-xs">
                    {t('models.lineage', {
                      dataset: m.dataset_version,
                      origin: m.data_origin,
                      git: m.git_revision,
                      seed: m.seed,
                    })}
                  </p>
                </div>
                <span
                  className={`badge ${
                    m.stage === 'production'
                      ? 'bg-emerald-100 text-emerald-900 dark:bg-emerald-900/50 dark:text-emerald-200'
                      : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {m.stage}
                </span>
              </div>
              <div
                dir="ltr"
                className="break-all rounded-lg bg-slate-50 p-2.5 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300"
              >
                SHA-256: {m.artifact_checksum_sha256}
              </div>
              {/* Scrollable regions must be reachable by keyboard */}
              <pre
                dir="ltr"
                role="region"
                aria-label={t('models.metrics', { model: nameOf(m) })}
                // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
                tabIndex={0}
                className="max-h-36 overflow-auto rounded-lg bg-slate-950 p-2.5 text-[11px] text-slate-200"
              >
                {JSON.stringify(m.metrics, null, 2)}
              </pre>
              {m.stage !== 'production' && hasPlatformPermission('platform:model:promote') && (
                <button
                  type="button"
                  className="btn-primary text-xs"
                  onClick={() => {
                    promoteMutation.reset();
                    setPromoted(null);
                    setTarget(m);
                  }}
                >
                  {t('models.promote')}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      {target && (
        <ConfirmDialog
          title={t('models.promoteTitle', { model: nameOf(target) })}
          body={t('models.promoteBody')}
          confirmLabel={t('models.promote')}
          pending={promoteMutation.isPending}
          error={promoteMutation.error}
          onConfirm={() => promoteMutation.mutate(target)}
          onClose={() => setTarget(null)}
        />
      )}
    </div>
  );
};
