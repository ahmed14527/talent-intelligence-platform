import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Briefcase, Cpu, GitCompare, Info, Users } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { DashboardOverview } from '../types/api';
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const OverviewPage: React.FC = () => {
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['overview'],
    queryFn: () => apiRequest<DashboardOverview>('/organizations/overview'),
  });

  if (isLoading) return <LoadingSkeleton rows={6} />;
  if (error) return <ErrorAlert message={(error as Error).message} onRetry={() => void refetch()} />;
  if (!data) return null;

  const hasSynthetic = data.data_origins_present.includes('synthetic');
  const chartData = data.recent_matches
    .slice()
    .reverse()
    .map((m, idx) => ({
      name: `#${idx + 1}`,
      confidence: Number((m.calibrated_confidence * 100).toFixed(1)),
      similarity: Number((m.similarity_score * 100).toFixed(1)),
    }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Executive Overview</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Live workspace metrics for {data.organization_name}
          </p>
        </div>
        {hasSynthetic && (
          <div className="flex items-center gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
            <Info className="h-4 w-4" />
            Contains clearly labeled synthetic development records
          </div>
        )}
      </div>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="card flex items-center justify-between">
          <div>
            <p className="text-xs font-medium uppercase text-slate-500">Candidates</p>
            <p className="mt-1 text-2xl font-bold">{data.candidates_count}</p>
          </div>
          <Users className="h-8 w-8 text-brand-600/70" />
        </div>
        <div className="card flex items-center justify-between">
          <div>
            <p className="text-xs font-medium uppercase text-slate-500">Open Jobs</p>
            <p className="mt-1 text-2xl font-bold">
              {data.open_jobs_count} <span className="text-sm font-normal text-slate-400">/ {data.jobs_count}</span>
            </p>
          </div>
          <Briefcase className="h-8 w-8 text-emerald-600/70" />
        </div>
        <div className="card flex items-center justify-between">
          <div>
            <p className="text-xs font-medium uppercase text-slate-500">Matching Runs</p>
            <p className="mt-1 text-2xl font-bold">{data.matching_runs_count}</p>
            <p className="text-xs text-slate-500">
              Avg calibrated confidence:{' '}
              {data.avg_calibrated_confidence !== null
                ? `${(data.avg_calibrated_confidence * 100).toFixed(1)}%`
                : 'N/A'}
            </p>
          </div>
          <GitCompare className="h-8 w-8 text-indigo-600/70" />
        </div>
        <div className="card flex items-center justify-between">
          <div>
            <p className="text-xs font-medium uppercase text-slate-500">Registered Models</p>
            <p className="mt-1 text-2xl font-bold">{data.active_models_count}</p>
          </div>
          <Cpu className="h-8 w-8 text-purple-600/70" />
        </div>
      </div>

      <div className="card">
        <h2 className="mb-4 text-base font-semibold">Recent Calibrated Confidence vs Raw Similarity (%)</h2>
        {chartData.length === 0 ? (
          <EmptyState
            title="No matching inferences recorded yet"
            description="Run candidate-job matching or ranking to populate real-time inference telemetry."
          />
        ) : (
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 100]} />
                <Tooltip />
                <Bar dataKey="confidence" name="Calibrated Confidence (%)" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                <Bar dataKey="similarity" name="Raw Cosine Similarity (%)" fill="#94a3b8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
};
