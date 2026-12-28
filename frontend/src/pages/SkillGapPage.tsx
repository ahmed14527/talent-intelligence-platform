import React, { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Sparkles } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { SkillGapItem, SkillGapResponse } from '../types/api';
import { CandidatePicker, JobPicker } from '../components/EntityPicker';
import { ErrorAlert, Notice, PageHeader } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

const MissingSkills: React.FC<{ title: string; items: SkillGapItem[]; tone: string }> = ({ title, items, tone }) => {
  const { t, percent } = useI18n();
  return (
    <div className="card space-y-3">
      <h2 className={`text-sm font-semibold ${tone}`}>{title}</h2>
      {items.length === 0 && <p className="text-muted text-xs">{t('common.none')}</p>}
      <ul className="space-y-2 text-xs">
        {items.map((s) => (
          <li key={s.skill} className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-700">
            <div className="flex justify-between gap-2 font-semibold">
              <bdi>{s.skill}</bdi>
              <span>{t('gaps.importance', { value: percent(s.importance_score) })}</span>
            </div>
            {s.transferable_sources && s.transferable_sources.length > 0 && (
              <div className="mt-1 text-emerald-800 dark:text-emerald-300">
                {t('gaps.transferable', {
                  skills: s.transferable_sources.map((source) => source.candidate_skill).join(', '),
                })}
              </div>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
};

export const SkillGapPage: React.FC = () => {
  const { t, number, percent, errorText } = useI18n();
  const [candidateId, setCandidateId] = useState('');
  const [jobId, setJobId] = useState('');

  const analyzeMutation = useMutation({
    mutationFn: () =>
      apiRequest<SkillGapResponse>('/recommendations/skill-gaps', {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId, job_id: jobId }),
      }),
  });
  const result = analyzeMutation.data;
  const select = (set: (id: string) => void) => (id: string) => {
    set(id);
    analyzeMutation.reset();
  };

  return (
    <div className="space-y-6">
      <PageHeader title={t('gaps.title')} subtitle={t('gaps.subtitle')} />
      <Notice>{t('disclosure.decisionSupport')}</Notice>

      <div className="card space-y-4">
        <div className="grid gap-4 md:grid-cols-2">
          <CandidatePicker value={candidateId} onChange={select(setCandidateId)} />
          <JobPicker value={jobId} onChange={select(setJobId)} />
        </div>
        <button
          type="button"
          className="btn-primary"
          disabled={!candidateId || !jobId || analyzeMutation.isPending}
          onClick={() => analyzeMutation.mutate()}
        >
          <Sparkles aria-hidden className="h-4 w-4" />
          {t(analyzeMutation.isPending ? 'gaps.running' : 'gaps.run')}
        </button>
      </div>

      {analyzeMutation.error && <ErrorAlert message={errorText(analyzeMutation.error)} />}

      {result && (
        <div className="space-y-4">
          <div role="status" className="card flex flex-wrap items-center justify-between gap-4">
            <div>
              <p className="text-muted text-xs">{t('gaps.coverage')}</p>
              <p className="text-3xl font-bold text-brand-600 dark:text-brand-400">
                {percent(result.required_skill_coverage)}
              </p>
            </div>
            <div className="text-muted text-end text-xs">
              <div>{t('gaps.taxonomy', { source: result.taxonomy_source })}</div>
              <div>
                {t('common.model')} {result.model_version} · {t('common.ms', { count: number(result.latency_ms, 1) })}
              </div>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <div className="card space-y-3">
              <h2 className="text-sm font-semibold text-emerald-800 dark:text-emerald-300">
                {t('gaps.matched', { count: result.matched_skills.length })}
              </h2>
              {result.matched_skills.length === 0 && <p className="text-muted text-xs">{t('common.none')}</p>}
              <ul className="flex flex-wrap gap-1.5">
                {result.matched_skills.map((s) => (
                  <li
                    key={s.skill}
                    className="badge bg-emerald-100 text-emerald-900 dark:bg-emerald-900/40 dark:text-emerald-200"
                  >
                    {s.skill}
                  </li>
                ))}
              </ul>
            </div>
            <MissingSkills
              title={t('gaps.missingRequired', { count: result.missing_required_skills.length })}
              items={result.missing_required_skills}
              tone="text-rose-700 dark:text-rose-300"
            />
            <MissingSkills
              title={t('gaps.missingPreferred', { count: result.missing_preferred_skills.length })}
              items={result.missing_preferred_skills}
              tone="text-amber-800 dark:text-amber-300"
            />
          </div>
        </div>
      )}
    </div>
  );
};
