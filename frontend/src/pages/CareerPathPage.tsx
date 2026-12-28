import React, { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Compass } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { CareerPathResponse } from '../types/api';
import { CandidatePicker } from '../components/EntityPicker';
import { ErrorAlert, Notice, PageHeader } from '../components/StateViews';
import { useI18n } from '../i18n/I18nContext';

export const CareerPathPage: React.FC = () => {
  const { t, number, percent, errorText } = useI18n();
  const [candidateId, setCandidateId] = useState('');

  const recMutation = useMutation({
    mutationFn: () =>
      apiRequest<CareerPathResponse>('/recommendations/career-path', {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId, top_k: 5 }),
      }),
  });
  const result = recMutation.data;
  const chartData =
    result?.recommendations.map((r) => ({
      role: r.role_title.slice(0, 22),
      score: Number((r.recommendation_score * 100).toFixed(1)),
      alignment: Number((r.current_skill_alignment * 100).toFixed(1)),
    })) ?? [];

  return (
    <div className="space-y-6">
      <PageHeader title={t('career.title')} subtitle={t('career.subtitle')} />
      <Notice>
        <p>{t('career.disclaimer')}</p>
        <p>{t('disclosure.decisionSupport')}</p>
      </Notice>

      <div className="card space-y-4">
        <div className="max-w-md">
          <CandidatePicker
            value={candidateId}
            onChange={(id) => {
              setCandidateId(id);
              recMutation.reset();
            }}
          />
        </div>
        <button
          type="button"
          className="btn-primary"
          disabled={!candidateId || recMutation.isPending}
          onClick={() => recMutation.mutate()}
        >
          <Compass aria-hidden className="h-4 w-4" />
          {t(recMutation.isPending ? 'career.running' : 'career.run')}
        </button>
      </div>

      {recMutation.error && <ErrorAlert message={errorText(recMutation.error)} />}

      {result && (
        <div className="space-y-4">
          {/* The cards below carry the same values as text */}
          <div className="card h-64" dir="ltr" aria-hidden>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} accessibilityLayer={false}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="role" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} />
                <Tooltip />
                <Bar dataKey="score" name={t('career.score')} fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="alignment" name={t('career.alignment')} fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <ul className="grid gap-4 md:grid-cols-2" aria-label={t('career.title')}>
            {result.recommendations.map((r) => (
              <li key={r.role_category} className="card space-y-2">
                <div>
                  <h2 className="font-semibold">
                    <bdi>{r.role_title}</bdi>
                  </h2>
                  <span className="text-muted text-xs">{r.onet_code}</span>
                </div>
                <dl className="flex gap-6 text-xs">
                  <div>
                    <dt className="text-muted">{t('career.score')}</dt>
                    <dd className="text-base font-bold">{number(r.recommendation_score * 100, 1)}</dd>
                  </div>
                  <div>
                    <dt className="text-muted">{t('career.alignment')}</dt>
                    <dd className="text-base font-bold">{percent(r.current_skill_alignment)}</dd>
                  </div>
                </dl>
                <p className="text-muted text-xs">
                  {r.required_skill_transitions.length > 0
                    ? t('career.transitions', { skills: r.required_skill_transitions.join(', ') })
                    : t('career.allSatisfied')}
                </p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
