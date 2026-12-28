import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import { ErrorAlert, LoadingSkeleton, PageHeader } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

interface MLMetricsData {
  total_inferences_logged: number;
  latency_ms: { p50: number; p95: number; p99: number };
  drift_report: {
    overall_status: string;
    prediction_drift?: { psi: number; ks_statistic: number };
  } | null;
  recent_inferences: Array<{
    id: string;
    model_name: string;
    model_version: string;
    task_type: string;
    batch_size: number;
    latency_ms: number;
    device: string;
    mean_score: number | null;
  }>;
}

/** The remote inference service reports fewer fields than an in-process engine. */
interface MLHealthData {
  ready?: boolean;
  device?: string;
  embedding_cache?: { hits: number; misses: number };
}

const DRIFT_STATUSES = ['stable', 'warning', 'critical'] as const;

const StatCard: React.FC<{ label: string; value: string; note?: string }> = ({ label, value, note }) => (
  <div className="card">
    <p className="text-muted text-xs">{label}</p>
    <p className="mt-1 text-xl font-bold">{value}</p>
    {note && <p className="text-muted mt-1 text-xs">{note}</p>}
  </div>
);

export const MonitoringPage: React.FC = () => {
  const { t, number, errorText } = useI18n();
  const metricsQ = useQuery({
    queryKey: ['ml-metrics'],
    queryFn: () => apiRequest<MLMetricsData>('/ml/metrics'),
    refetchInterval: 30_000,
  });
  const healthQ = useQuery({
    queryKey: ['ml-health'],
    queryFn: () => apiRequest<MLHealthData>('/ml/health'),
    refetchInterval: 30_000,
  });

  if (metricsQ.isLoading || healthQ.isLoading) return <LoadingSkeleton rows={6} />;
  if (metricsQ.error) {
    return <ErrorAlert message={errorText(metricsQ.error)} onRetry={() => void metricsQ.refetch()} />;
  }
  if (!metricsQ.data) return null;

  const { latency_ms: latency, drift_report: report, recent_inferences: recent, ...metrics } = metricsQ.data;
  const health = healthQ.data;
  const drift = report?.prediction_drift;
  const status = DRIFT_STATUSES.find((s) => s === report?.overall_status) ?? 'unknown';

  return (
    <div className="space-y-6">
      <PageHeader title={t('monitoring.title')} subtitle={t('monitoring.subtitle')} />
      {healthQ.error && <ErrorAlert message={errorText(healthQ.error)} onRetry={() => void healthQ.refetch()} />}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard label={t('monitoring.logged')} value={number(metrics.total_inferences_logged)} />
        <StatCard
          label={t('monitoring.latency')}
          value={t('common.ms', {
            count: [latency.p50, latency.p95, latency.p99].map((v) => number(v, 1)).join(' / '),
          })}
        />
        <StatCard
          label={t('monitoring.device')}
          value={(health?.ready !== false && health?.device?.toUpperCase()) || t('monitoring.unavailable')}
          note={
            health?.embedding_cache &&
            t('monitoring.cache', {
              hits: number(health.embedding_cache.hits),
              misses: number(health.embedding_cache.misses),
            })
          }
        />
        <StatCard
          label={t('monitoring.drift')}
          value={t(`monitoring.drift.${status}`)}
          note={
            drift
              ? t('monitoring.driftValues', { psi: number(drift.psi, 3), ks: number(drift.ks_statistic, 3) })
              : t('monitoring.driftPending')
          }
        />
      </div>

      <div className="card overflow-x-auto">
        <h2 className="mb-3 text-base font-semibold">{t('monitoring.recent')}</h2>
        {recent.length === 0 ? (
          <p className="text-muted text-sm">{t('monitoring.empty')}</p>
        ) : (
          <table className="w-full text-xs">
            <caption className="sr-only">{t('monitoring.recent')}</caption>
            <thead className="text-muted border-b border-slate-200 dark:border-slate-800">
              <tr>
                {(
                  [
                    'common.model',
                    'monitoring.task',
                    'monitoring.batch',
                    'monitoring.latencyMs',
                    'monitoring.meanScore',
                    'monitoring.deviceColumn',
                  ] as const
                ).map((key) => (
                  <th key={key} scope="col" className="py-2 pe-4 text-start">
                    {t(key)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {recent.map((row) => (
                <tr key={row.id}>
                  <td className="py-2 pe-4 font-mono">
                    <bdi>
                      {row.model_name}:{row.model_version}
                    </bdi>
                  </td>
                  <td className="py-2 pe-4">{row.task_type}</td>
                  <td className="py-2 pe-4">{number(row.batch_size)}</td>
                  <td className="py-2 pe-4">{number(row.latency_ms, 1)}</td>
                  <td className="py-2 pe-4">{row.mean_score === null ? '—' : number(row.mean_score, 3)}</td>
                  <td className="py-2 uppercase">{row.device}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
