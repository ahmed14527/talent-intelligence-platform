import React from 'react';
import { useMutation } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';
import { Trophy } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { RankingResponse } from '../types/api';
import { JobPicker } from '../components/EntityPicker';
import { EmptyState, ErrorAlert, Notice, PageHeader } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

export const RankingPage: React.FC = () => {
  const { t, number, percent, errorText } = useI18n();
  const [searchParams, setSearchParams] = useSearchParams();
  const jobId = searchParams.get('jobId') ?? '';

  const rankMutation = useMutation({
    mutationFn: () =>
      apiRequest<RankingResponse>(`/ranking/jobs/${jobId}`, {
        method: 'POST',
        body: JSON.stringify({ limit: 50 }),
      }),
  });
  const ranking = rankMutation.data;

  return (
    <div className="space-y-6">
      <PageHeader title={t('ranking.title')} subtitle={t('ranking.subtitle')} />
      <Notice>{t('disclosure.decisionSupport')}</Notice>

      <div className="card space-y-4">
        <div className="max-w-md">
          <JobPicker
            value={jobId}
            onChange={(id) => {
              setSearchParams(id ? { jobId: id } : {}, { replace: true });
              rankMutation.reset();
            }}
          />
        </div>
        <button
          type="button"
          className="btn-primary"
          disabled={!jobId || rankMutation.isPending}
          onClick={() => rankMutation.mutate()}
        >
          <Trophy aria-hidden className="h-4 w-4" />
          {t(rankMutation.isPending ? 'ranking.running' : 'ranking.run')}
        </button>
      </div>

      {rankMutation.error && <ErrorAlert message={errorText(rankMutation.error)} />}
      {ranking && ranking.ranked_candidates.length === 0 && (
        <EmptyState title={t('ranking.emptyTitle')} description={t('ranking.emptyBody')} />
      )}

      {ranking && ranking.ranked_candidates.length > 0 && (
        <section className="space-y-3" aria-label={t('ranking.title')}>
          <div role="status" className="text-muted flex flex-wrap items-center justify-between gap-2 text-xs">
            <span>
              {t('ranking.meta', {
                job: ranking.job_title,
                ranking: ranking.model_version,
                matching: ranking.matching_model_version,
              })}
            </span>
            <span>{t('common.ms', { count: number(ranking.latency_ms, 1) })}</span>
          </div>
          {ranking.candidates_eligible > ranking.candidates_scored && (
            <Notice tone="warning">
              {t('ranking.partial', {
                scored: number(ranking.candidates_scored),
                eligible: number(ranking.candidates_eligible),
              })}
            </Notice>
          )}
          <ol className="space-y-3">
            {ranking.ranked_candidates.map((rc) => {
              const topDrivers = Object.entries(rc.feature_contributions)
                .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                .slice(0, 4);
              return (
                <li key={rc.candidate_id} className="card space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-3">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-brand-600 text-sm font-bold text-white">
                        <span className="sr-only">{t('ranking.position', { position: rc.rank_position })}</span>
                        <span aria-hidden>{number(rc.rank_position)}</span>
                      </span>
                      <div>
                        <h2 className="font-semibold">
                          <bdi>{rc.candidate_name}</bdi>
                        </h2>
                        <div className="text-muted text-xs">
                          <bdi>{rc.current_role || t('profile.roleUnknown')}</bdi>
                        </div>
                      </div>
                    </div>
                    <dl className="flex gap-4 text-end text-xs">
                      <div>
                        <dt className="text-muted">{t('ranking.score')}</dt>
                        <dd className="text-base font-bold">{number(rc.ranking_score, 3)}</dd>
                      </div>
                      <div>
                        <dt className="text-muted">{t('matching.confidence')}</dt>
                        <dd className="text-base font-bold text-brand-600 dark:text-brand-400">
                          {percent(rc.calibrated_confidence)}
                        </dd>
                      </div>
                    </dl>
                  </div>
                  <p dir="auto" className="text-xs text-slate-600 dark:text-slate-300">
                    {rc.explanation.summary}
                  </p>
                  <ul className="flex flex-wrap gap-2" dir="ltr" aria-label={t('ranking.drivers')}>
                    {topDrivers.map(([feature, value]) => (
                      <li
                        key={feature}
                        className="badge bg-slate-100 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                      >
                        {feature}: {value >= 0 ? '+' : ''}
                        {value.toFixed(3)}
                      </li>
                    ))}
                  </ul>
                </li>
              );
            })}
          </ol>
        </section>
      )}
    </div>
  );
};
