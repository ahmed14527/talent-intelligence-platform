import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Briefcase, Cpu, GitCompare, Users } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { DashboardOverview } from '../types/api';
import { EmptyState, ErrorAlert, LoadingSkeleton, Notice, PageHeader } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

const StatCard: React.FC<{ label: string; icon: typeof Users; note?: string; children: React.ReactNode }> = ({
  label,
  icon: Icon,
  note,
  children,
}) => (
  <div className="card flex items-center justify-between">
    <div>
      <p className="text-muted text-xs font-medium">{label}</p>
      <p className="mt-1 text-2xl font-bold">{children}</p>
      {note && <p className="text-muted text-xs">{note}</p>}
    </div>
    <Icon aria-hidden className="h-8 w-8 text-brand-600 dark:text-brand-400" />
  </div>
);

export const OverviewPage: React.FC = () => {
  const { t, number, percent, errorText } = useI18n();
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['overview'],
    queryFn: () => apiRequest<DashboardOverview>('/organizations/overview'),
  });

  if (isLoading) return <LoadingSkeleton rows={6} />;
  if (error) return <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />;
  if (!data) return null;

  const chartData = data.recent_matches
    .slice()
    .reverse()
    .map((m, idx) => ({
      name: `#${idx + 1}`,
      confidence: Number((m.calibrated_confidence * 100).toFixed(1)),
      similarity: Number((m.similarity_score * 100).toFixed(1)),
    }));
  const average = data.avg_calibrated_confidence;

  return (
    <div className="space-y-6">
      <PageHeader
        title={t('overview.title')}
        subtitle={t('overview.subtitle', { org: data.organization_name })}
        action={
          data.data_origins_present.includes('synthetic') && (
            <Notice tone="warning">{t('overview.synthetic')}</Notice>
          )
        }
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label={t('nav.candidates')} icon={Users}>
          {number(data.candidates_count)}
        </StatCard>
        <StatCard label={t('overview.openJobs')} icon={Briefcase}>
          {number(data.open_jobs_count)}{' '}
          <span className="text-muted text-sm font-normal">
            {t('overview.ofTotal', { total: number(data.jobs_count) })}
          </span>
        </StatCard>
        <StatCard
          label={t('overview.runs')}
          icon={GitCompare}
          note={t('overview.avgConfidence', {
            value: average !== null ? percent(average) : t('overview.notAvailable'),
          })}
        >
          {number(data.matching_runs_count)}
        </StatCard>
        <StatCard label={t('overview.models')} icon={Cpu}>
          {number(data.active_models_count)}
        </StatCard>
      </div>

      {chartData.length === 0 ? (
        <EmptyState title={t('overview.emptyTitle')} description={t('overview.emptyBody')} />
      ) : (
        <div className="card">
          <h2 className="mb-4 text-base font-semibold">{t('overview.chartTitle')}</h2>
          <div className="h-64 w-full" dir="ltr" aria-hidden>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} accessibilityLayer={false}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 100]} />
                <Tooltip />
                <Bar dataKey="confidence" name={t('overview.confidence')} fill="#4f46e5" radius={[4, 4, 0, 0]} />
                <Bar dataKey="similarity" name={t('overview.similarity')} fill="#94a3b8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          {/* Same data for screen readers, which cannot use the drawing */}
          <table className="sr-only">
            <caption>{t('overview.chartTitle')}</caption>
            <thead>
              <tr>
                <th scope="col">#</th>
                <th scope="col">{t('overview.confidence')}</th>
                <th scope="col">{t('overview.similarity')}</th>
              </tr>
            </thead>
            <tbody>
              {chartData.map((row) => (
                <tr key={row.name}>
                  <th scope="row">{row.name}</th>
                  <td>{row.confidence}</td>
                  <td>{row.similarity}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
