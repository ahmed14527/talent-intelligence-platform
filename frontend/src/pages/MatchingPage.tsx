import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { GitCompare } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate, Job, MatchResult, Paginated } from '../types/api';
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const MatchingPage: React.FC = () => {
  const qc = useQueryClient();
  const [candidateId, setCandidateId] = useState('');
  const [jobId, setJobId] = useState('');
  const [latestResult, setLatestResult] = useState<MatchResult | null>(null);

  const candsQ = useQuery({
    queryKey: ['candidates-select'],
    queryFn: () => apiRequest<Paginated<Candidate>>('/candidates?limit=100'),
  });
  const jobsQ = useQuery({
    queryKey: ['jobs-select'],
    queryFn: () => apiRequest<Paginated<Job>>('/jobs?limit=100'),
  });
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
    onSuccess: (res) => {
      setLatestResult(res);
      void qc.invalidateQueries({ queryKey: ['matching-history'] });
      void qc.invalidateQueries({ queryKey: ['overview'] });
    },
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Semantic Matching (Model A)</h1>
        <p className="text-sm text-slate-500">
          Dual-Encoder PyTorch Transformer computing L2-normalized cosine similarity + Platt-calibrated confidence.
        </p>
      </div>

      <div className="card grid gap-4 md:grid-cols-3">
        <select className="input-field" value={candidateId} onChange={(e) => setCandidateId(e.target.value)}>
          <option value="">Select Candidate...</option>
          {candsQ.data?.items.map((c) => (
            <option key={c.id} value={c.id}>
              {c.full_name} ({c.current_role || 'Candidate'})
            </option>
          ))}
        </select>
        <select className="input-field" value={jobId} onChange={(e) => setJobId(e.target.value)}>
          <option value="">Select Job...</option>
          {jobsQ.data?.items.map((j) => (
            <option key={j.id} value={j.id}>
              {j.title}
            </option>
          ))}
        </select>
        <button
          className="btn-primary"
          disabled={!candidateId || !jobId || scoreMutation.isPending}
          onClick={() => scoreMutation.mutate()}
        >
          <GitCompare className="h-4 w-4" />
          {scoreMutation.isPending ? 'Scoring...' : 'Score Candidate-Job Match'}
        </button>
      </div>

      {scoreMutation.error && <ErrorAlert message={(scoreMutation.error as Error).message} />}

      {latestResult && (
        <div className="card space-y-4 border-brand-500/40">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-semibold">Latest Match Explanation</h2>
            <span className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
              Model {latestResult.model_version} · {latestResult.latency_ms.toFixed(1)} ms
            </span>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-lg bg-brand-50 p-4 dark:bg-brand-600/10">
              <p className="text-xs font-medium uppercase text-brand-700 dark:text-brand-200">
                Calibrated Confidence (Platt Validation Target)
              </p>
              <p className="mt-1 text-3xl font-bold text-brand-700 dark:text-brand-200">
                {(latestResult.calibrated_confidence * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg bg-slate-100 p-4 dark:bg-slate-800">
              <p className="text-xs font-medium uppercase text-slate-500">
                Raw Cosine Similarity (Unscaled Geometry)
              </p>
              <p className="mt-1 text-3xl font-bold">{latestResult.similarity_score.toFixed(4)}</p>
            </div>
          </div>
          <p className="text-sm text-slate-700 dark:text-slate-300">{latestResult.explanation.summary}</p>
          <p className="text-xs text-slate-500">{latestResult.explanation.score_disclosure}</p>
        </div>
      )}

      <div className="card">
        <h2 className="mb-4 text-base font-semibold">Matching History</h2>
        {historyQ.isLoading && <LoadingSkeleton rows={4} />}
        {historyQ.error && <ErrorAlert message={(historyQ.error as Error).message} />}
        {historyQ.data && historyQ.data.items.length === 0 && (
          <EmptyState title="No match records yet" description="Score a candidate-job pair above." />
        )}
        {historyQ.data && historyQ.data.items.length > 0 && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Calibrated Confidence</th>
                  <th className="py-2 pr-4">Raw Cosine</th>
                  <th className="py-2 pr-4">Summary</th>
                  <th className="py-2">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {historyQ.data.items.map((m) => (
                  <tr key={m.id}>
                    <td className="py-2.5 pr-4 font-mono text-xs">{m.model_version}</td>
                    <td className="py-2.5 pr-4 font-semibold">{(m.calibrated_confidence * 100).toFixed(1)}%</td>
                    <td className="py-2.5 pr-4 font-mono text-xs">{m.similarity_score.toFixed(4)}</td>
                    <td className="py-2.5 pr-4 text-xs text-slate-600 dark:text-slate-300">{m.explanation.summary}</td>
                    <td className="py-2.5 text-xs text-slate-500">{m.latency_ms.toFixed(1)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
