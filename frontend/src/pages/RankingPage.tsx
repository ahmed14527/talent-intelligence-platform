import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';
import { Trophy } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Job, Paginated, RankingResponse } from '../types/api';
import { EmptyState, ErrorAlert } from '../components/StateViews';

export const RankingPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const [jobId, setJobId] = useState(searchParams.get('jobId') || '');
  const [ranking, setRanking] = useState<RankingResponse | null>(null);

  const jobsQ = useQuery({
    queryKey: ['jobs-for-ranking'],
    queryFn: () => apiRequest<Paginated<Job>>('/jobs?limit=100'),
  });

  const rankMutation = useMutation({
    mutationFn: () =>
      apiRequest<RankingResponse>(`/ranking/jobs/${jobId}`, {
        method: 'POST',
        body: JSON.stringify({ limit: 50 }),
      }),
    onSuccess: (res) => setRanking(res),
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Candidate Ranking (Model B)</h1>
        <p className="text-sm text-slate-500">
          PyTorch Learning-to-Rank model scoring all tenant candidates for a target role with gradient feature attributions.
        </p>
      </div>

      <div className="card flex flex-wrap gap-3">
        <select className="input-field max-w-md flex-1" value={jobId} onChange={(e) => setJobId(e.target.value)}>
          <option value="">Select Job to Rank Candidates...</option>
          {jobsQ.data?.items.map((j) => (
            <option key={j.id} value={j.id}>
              {j.title}
            </option>
          ))}
        </select>
        <button className="btn-primary" disabled={!jobId || rankMutation.isPending} onClick={() => rankMutation.mutate()}>
          <Trophy className="h-4 w-4" />
          {rankMutation.isPending ? 'Ranking...' : 'Run Learning-to-Rank'}
        </button>
      </div>

      {rankMutation.error && <ErrorAlert message={(rankMutation.error as Error).message} />}

      {ranking && ranking.ranked_candidates.length === 0 && (
        <EmptyState title="No candidates available" description="Add candidates to rank against this job." />
      )}

      {ranking && ranking.ranked_candidates.length > 0 && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between text-xs text-slate-500">
            <span>
              Job: <strong className="text-slate-800 dark:text-slate-100">{ranking.job_title}</strong> · Mode:{' '}
              {ranking.ranking_mode} · Ranking {ranking.model_version} / Matching {ranking.matching_model_version}
            </span>
            <span>{ranking.latency_ms.toFixed(1)} ms</span>
          </div>
          {ranking.ranked_candidates.map((rc) => {
            const topDrivers = Object.entries(rc.feature_contributions)
              .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
              .slice(0, 4);
            return (
              <div key={rc.candidate_id} className="card space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-3">
                    <span className="flex h-8 w-8 items-center justify-center rounded-full bg-brand-600 text-sm font-bold text-white">
                      #{rc.rank_position}
                    </span>
                    <div>
                      <div className="font-semibold">{rc.candidate_name}</div>
                      <div className="text-xs text-slate-500">{rc.current_role || 'Candidate'}</div>
                    </div>
                  </div>
                  <div className="flex gap-4 text-right text-xs">
                    <div>
                      <div className="text-slate-400">LTR Score</div>
                      <div className="text-base font-bold">{rc.ranking_score.toFixed(3)}</div>
                    </div>
                    <div>
                      <div className="text-slate-400">Calibrated Conf.</div>
                      <div className="text-base font-bold text-brand-600">
                        {(rc.calibrated_confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-300">{rc.explanation.summary}</p>
                <div className="flex flex-wrap gap-2">
                  {topDrivers.map(([feat, val]) => (
                    <span
                      key={feat}
                      className="badge bg-slate-100 font-mono text-[11px] text-slate-700 dark:bg-slate-800 dark:text-slate-300"
                    >
                      {feat}: {val >= 0 ? '+' : ''}
                      {val.toFixed(3)}
                    </span>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
