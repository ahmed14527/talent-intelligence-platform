import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';
import { Trophy } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Job, JobRequirement } from '../types/api';
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useI18n } from '../i18n/I18nContext';

const SkillList: React.FC<{ title: string; items: JobRequirement[] }> = ({ title, items }) => {
  const { t } = useI18n();
  return (
    <div>
      <h2 className="mb-2 text-sm font-semibold">{title}</h2>
      {items.length === 0 ? (
        <p className="text-muted text-xs">{t('common.none')}</p>
      ) : (
        <ul className="flex flex-wrap gap-1.5">
          {items.map((r) => (
            <li key={r.id} className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
              {r.normalized_skill}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};

export const JobDetailsPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const { t, number, errorText } = useI18n();
  const { hasPermission } = useAuth();
  const { data: job, isLoading, error, refetch } = useQuery({
    queryKey: ['job', id],
    queryFn: () => apiRequest<Job>(`/jobs/${id}`),
    enabled: Boolean(id),
  });

  if (isLoading) return <LoadingSkeleton rows={4} />;
  if (error) return <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />;
  if (!job) return null;

  const required = job.requirements.filter((r) => r.requirement_type === 'required');
  const preferred = job.requirements.filter((r) => r.requirement_type === 'preferred');
  const facts = [
    job.department || t('jobs.general'),
    job.location,
    t('jobs.minYears', { count: number(job.min_experience_years) }),
    job.education_requirement,
  ].filter(Boolean);

  return (
    <div className="space-y-6">
      <div className="card flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">
            <bdi>{job.title}</bdi>
          </h1>
          <p className="text-muted mt-1 text-sm">{facts.join(' · ')}</p>
        </div>
        {hasPermission('ranking:run') && (
          <Link to={`/ranking?jobId=${job.id}`} className="btn-primary">
            <Trophy aria-hidden className="h-4 w-4" /> {t('jobs.rank')}
          </Link>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="card space-y-4 lg:col-span-2">
          <h2 className="text-base font-semibold">{t('jobs.description')}</h2>
          <p dir="auto" className="whitespace-pre-line text-sm text-slate-600 dark:text-slate-300">
            {job.description || t('jobs.noDescription')}
          </p>
          {job.responsibilities && (
            <>
              <h2 className="text-base font-semibold">{t('jobs.responsibilities')}</h2>
              <p dir="auto" className="whitespace-pre-line text-sm text-slate-600 dark:text-slate-300">
                {job.responsibilities}
              </p>
            </>
          )}
        </div>
        <div className="card space-y-4">
          <SkillList title={t('jobs.requiredSkills', { count: required.length })} items={required} />
          <SkillList title={t('jobs.preferredSkills', { count: preferred.length })} items={preferred} />
        </div>
      </div>
    </div>
  );
};
