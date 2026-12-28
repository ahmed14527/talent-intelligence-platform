import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiRequest } from '../api/client';
import type { RegisteredModel } from '../types/api';
import { OriginBadge } from '../components/OriginBadge';
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

const VALIDATION_METRICS = [
  ['val_roc_auc', 'Val ROC-AUC'],
  ['val_ndcg_at_5', 'Val NDCG@5'],
  ['val_micro_f1', 'Val Micro-F1'],
  ['val_mean_ap', 'Val mAP'],
] as const;

export const ExperimentsPage: React.FC = () => {
  const { t, errorText } = useI18n();
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['ml-experiments'],
    queryFn: () => apiRequest<{ items: RegisteredModel[]; total: number }>('/ml/experiments'),
  });

  if (isLoading) return <LoadingSkeleton rows={5} />;
  if (error) return <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />;

  return (
    <div className="space-y-6">
      <PageHeader title={t('experiments.title')} subtitle={t('experiments.subtitle')} />

      {!data || data.items.length === 0 ? (
        <EmptyState title={t('experiments.emptyTitle')} description={t('experiments.emptyBody')} />
      ) : (
        data.items.map((exp) => {
          const model = `${exp.model_name}:${exp.version}`;
          const history = exp.training_history ?? [];
          return (
            <section key={model} className="card space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold" dir="ltr">
                    {model}
                  </h2>
                  <p className="text-muted text-xs">
                    {t('experiments.meta', { run: exp.mlflow_run_id || '—', seed: exp.seed })}
                  </p>
                </div>
                <OriginBadge origin={exp.data_origin} />
              </div>
              {history.length > 0 && (
                <div className="h-56 w-full" dir="ltr" role="img" aria-label={t('experiments.chart', { model })}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={history} accessibilityLayer={false}>
                      <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                      <XAxis dataKey="epoch" />
                      <YAxis />
                      <Tooltip />
                      <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4f46e5" strokeWidth={2} />
                      {VALIDATION_METRICS.filter(([key]) => history[0][key] !== undefined).map(([key, name]) => (
                        <Line key={key} type="monotone" dataKey={key} name={name} stroke="#10b981" strokeWidth={2} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </section>
          );
        })
      )}
    </div>
  );
};
