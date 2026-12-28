import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { GitCompare } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { MatchResult, Paginated } from '../types/api';
import { CandidatePicker, JobPicker } from '../components/EntityPicker';
import { EmptyState, ErrorAlert, LoadingSkeleton, Notice, PageHeader } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useI18n } from '../i18n/I18nContext';

export const MatchingPage: React.FC = () => {
  const qc = useQueryClient();
  const { t, number, percent, date, errorText } = useI18n();
  const { hasPermission } = useAuth();
  const [candidateId, setCandidateId] = useState('');
  const [jobId, setJobId] = useState('');

  const historyQ = useQuery({
    queryKey: ['matching-history'],
    queryFn: () => apiRequest<Paginated<MatchResult>>('/matching?limit=25'),
  });

  const scoreMutation = useMutation({
    mutationFn: () =>
      apiRequest<MatchResult>('/matching/score', {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId, job_id: jobId }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['matching-history'] });
      void qc.invalidateQueries({ queryKey: ['overview'] });
    },
  });
  const latest = scoreMutation.data;
  // A result must never be read as belonging to a newly selected pair
  const select = (set: (id: string) => void) => (id: string) => {
    set(id);
    scoreMutation.reset();
  };

  return (
    <div className="space-y-6">
      <PageHeader title={t('matching.title')} subtitle={t('matching.subtitle')} />
      <Notice>{t('disclosure.decisionSupport')}</Notice>

      {hasPermission('matching:run') && (
        <div className="card space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <CandidatePicker value={candidateId} onChange={select(setCandidateId)} />
            <JobPicker value={jobId} onChange={select(setJobId)} />
          </div>
          <button
            type="button"
            className="btn-primary"
            disabled={!candidateId || !jobId || scoreMutation.isPending}
            onClick={() => scoreMutation.mutate()}
          >
            <GitCompare aria-hidden className="h-4 w-4" />
            {t(scoreMutation.isPending ? 'matching.running' : 'matching.run')}
          </button>
        </div>
      )}

      {scoreMutation.error && <ErrorAlert message={errorText(scoreMutation.error)} />}

      <div aria-live="polite">
        {latest && (
          <div className="card space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-lg font-semibold">{t('matching.latest')}</h2>
              <span className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                {t('common.model')} {latest.model_version} · {t('common.ms', { count: number(latest.latency_ms, 1) })}
              </span>
            </div>
            <dl className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-lg bg-brand-50 p-4 text-brand-700 dark:bg-brand-600/10 dark:text-brand-200">
                <dt className="text-xs font-medium">{t('matching.confidence')}</dt>
                <dd className="mt-1 text-3xl font-bold">{percent(latest.calibrated_confidence)}</dd>
              </div>
              <div className="rounded-lg bg-slate-100 p-4 dark:bg-slate-800">
                <dt className="text-muted text-xs font-medium">{t('matching.similarity')}</dt>
                <dd className="mt-1 text-3xl font-bold">{number(latest.similarity_score, 4)}</dd>
              </div>
            </dl>
            <p dir="auto" className="text-sm text-slate-700 dark:text-slate-300">
              {latest.explanation.summary}
            </p>
            <p dir="auto" className="text-muted text-xs">
              {latest.explanation.score_disclosure}
            </p>
          </div>
        )}
      </div>

      <section className="space-y-4">
        <h2 className="text-base font-semibold">{t('matching.history')}</h2>
        {historyQ.isLoading && <LoadingSkeleton rows={4} />}
        {historyQ.error && (
          <ErrorAlert message={errorText(historyQ.error)} onRetry={() => void historyQ.refetch()} />
        )}
        {historyQ.data && historyQ.data.items.length === 0 && (
          <EmptyState title={t('matching.emptyTitle')} description={t('matching.emptyBody')} />
        )}
        {historyQ.data && historyQ.data.items.length > 0 && (
          <div className="card overflow-x-auto">
            <table className="w-full text-sm">
              <caption className="sr-only">{t('matching.history')}</caption>
              <thead className="text-muted border-b border-slate-200 text-xs dark:border-slate-800">
                <tr>
                  {(
                    [
                      'matching.date',
                      'common.model',
                      'matching.confidence',
                      'matching.similarity',
                      'matching.summary',
                      'matching.latency',
                    ] as const
                  ).map((key) => (
                    <th key={key} scope="col" className="py-2 pe-4 text-start">
                      {t(key)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {historyQ.data.items.map((m) => (
                  <tr key={m.id}>
                    <td className="whitespace-nowrap py-2.5 pe-4 text-xs">{date(m.created_at)}</td>
                    <td className="py-2.5 pe-4 font-mono text-xs">{m.model_version}</td>
                    <td className="py-2.5 pe-4 font-semibold">{percent(m.calibrated_confidence)}</td>
                    <td className="py-2.5 pe-4 font-mono text-xs">{number(m.similarity_score, 4)}</td>
                    <td dir="auto" className="py-2.5 pe-4 text-xs text-slate-600 dark:text-slate-300">
                      {m.explanation.summary}
                    </td>
                    <td className="text-muted whitespace-nowrap py-2.5 text-xs">
                      {t('common.ms', { count: number(m.latency_ms, 1) })}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
