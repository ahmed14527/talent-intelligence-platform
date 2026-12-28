import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';
import { Trophy } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Job } from '../types/api';
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const JobDetailsPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const { data: job, isLoading, error, refetch } = useQuery({
    queryKey: ['job', id],
    queryFn: () => apiRequest<Job>(`/jobs/${id}`),
    enabled: Boolean(id),
  });

  if (isLoading) return <LoadingSkeleton rows={4} />;
  if (error) return <ErrorAlert message={(error as Error).message} onRetry={() => void refetch()} />;
  if (!job) return null;

  const required = job.requirements.filter((r) => r.requirement_type === 'required');
  const preferred = job.requirements.filter((r) => r.requirement_type === 'preferred');

  return (
    <div className="space-y-6">
      <div className="card flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">{job.title}</h1>
          <p className="mt-1 text-sm text-slate-500">
            {job.department || 'General'} · {job.location || 'Remote'} · Min {job.min_experience_years} yrs · {job.education_requirement}
          </p>
        </div>
        <Link to={`/ranking?jobId=${job.id}`} className="btn-primary">
          <Trophy className="h-4 w-4" /> Rank Candidates for This Job
        </Link>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="card lg:col-span-2 space-y-4">
          <h2 className="text-base font-semibold">Description</h2>
          <p className="text-sm text-slate-600 dark:text-slate-300">{job.description || 'No description provided.'}</p>
          {job.responsibilities && (
            <>
              <h3 className="text-sm font-semibold">Responsibilities</h3>
              <p className="text-sm text-slate-600 dark:text-slate-300">{job.responsibilities}</p>
            </>
          )}
        </div>
        <div className="card space-y-4">
          <div>
            <h2 className="mb-2 text-sm font-semibold">Required Skills ({required.length})</h2>
            <div className="flex flex-wrap gap-1.5">
              {required.map((r) => (
                <span key={r.id} className="badge bg-brand-50 text-brand-700 dark:bg-brand-600/20 dark:text-brand-200">
                  {r.normalized_skill}
                </span>
              ))}
            </div>
          </div>
          <div>
            <h2 className="mb-2 text-sm font-semibold">Preferred Skills ({preferred.length})</h2>
            <div className="flex flex-wrap gap-1.5">
              {preferred.map((r) => (
                <span key={r.id} className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                  {r.normalized_skill}
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
