import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Sparkles } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate, Job, Paginated, SkillGapResponse } from '../types/api';
import { ErrorAlert } from '../components/StateViews';

export const SkillGapPage: React.FC = () => {
  const [candidateId, setCandidateId] = useState('');
  const [jobId, setJobId] = useState('');
  const [result, setResult] = useState<SkillGapResponse | null>(null);

  const candsQ = useQuery({
    queryKey: ['candidates-gap'],
    queryFn: () => apiRequest<Paginated<Candidate>>('/candidates?limit=100'),
  });
  const jobsQ = useQuery({
    queryKey: ['jobs-gap'],
    queryFn: () => apiRequest<Paginated<Job>>('/jobs?limit=100'),
  });

  const analyzeMutation = useMutation({
    mutationFn: () =>
      apiRequest<SkillGapResponse>('/recommendations/skill-gaps', {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId, job_id: jobId }),
      }),
    onSuccess: (res) => setResult(res),
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Skill Gap Analysis (Model C)</h1>
        <p className="text-sm text-slate-500">
          Identifies missing required/preferred skills and ESCO/O*NET-grounded transferable skill bridges.
        </p>
      </div>

      <div className="card grid gap-4 md:grid-cols-3">
        <select className="input-field" value={candidateId} onChange={(e) => setCandidateId(e.target.value)}>
          <option value="">Select Candidate...</option>
          {candsQ.data?.items.map((c) => (
            <option key={c.id} value={c.id}>
              {c.full_name}
            </option>
          ))}
        </select>
        <select className="input-field" value={jobId} onChange={(e) => setJobId(e.target.value)}>
          <option value="">Select Target Job...</option>
          {jobsQ.data?.items.map((j) => (
            <option key={j.id} value={j.id}>
              {j.title}
            </option>
          ))}
        </select>
        <button
          className="btn-primary"
          disabled={!candidateId || !jobId || analyzeMutation.isPending}
          onClick={() => analyzeMutation.mutate()}
        >
          <Sparkles className="h-4 w-4" />
          {analyzeMutation.isPending ? 'Analyzing...' : 'Analyze Skill Gaps'}
        </button>
      </div>

      {analyzeMutation.error && <ErrorAlert message={(analyzeMutation.error as Error).message} />}

      {result && (
        <div className="space-y-4">
          <div className="card flex flex-wrap items-center justify-between gap-4">
            <div>
              <p className="text-xs uppercase text-slate-500">Required Skill Coverage</p>
              <p className="text-3xl font-bold text-brand-600">
                {(result.required_skill_coverage * 100).toFixed(1)}%
              </p>
            </div>
            <div className="text-right text-xs text-slate-500">
              <div>Taxonomy: {result.taxonomy_source}</div>
              <div>Model {result.model_version} · {result.latency_ms.toFixed(1)} ms</div>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <div className="card space-y-3">
              <h2 className="text-sm font-semibold text-emerald-700 dark:text-emerald-300">
                Matched Skills ({result.matched_skills.length})
              </h2>
              <div className="flex flex-wrap gap-1.5">
                {result.matched_skills.map((s) => (
                  <span key={s.skill} className="badge bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-200">
                    {s.skill}
                  </span>
                ))}
              </div>
            </div>

            <div className="card space-y-3">
              <h2 className="text-sm font-semibold text-rose-700 dark:text-rose-300">
                Missing Required ({result.missing_required_skills.length})
              </h2>
              <ul className="space-y-2 text-xs">
                {result.missing_required_skills.map((s) => (
                  <li key={s.skill} className="rounded-lg border border-rose-200 p-2.5 dark:border-rose-900/60">
                    <div className="flex justify-between font-semibold">
                      <span>{s.skill}</span>
                      <span>imp {(s.importance_score * 100).toFixed(0)}%</span>
                    </div>
                    {s.transferable_sources && s.transferable_sources.length > 0 && (
                      <div className="mt-1 text-emerald-700 dark:text-emerald-300">
                        Transferable from: {s.transferable_sources.map((t) => `${t.candidate_skill} (${t.taxonomy_transfer_weight})`).join(', ')}
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            </div>

            <div className="card space-y-3">
              <h2 className="text-sm font-semibold text-amber-700 dark:text-amber-300">
                Missing Preferred ({result.missing_preferred_skills.length})
              </h2>
              <ul className="space-y-2 text-xs">
                {result.missing_preferred_skills.map((s) => (
                  <li key={s.skill} className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                    <div className="flex justify-between font-medium">
                      <span>{s.skill}</span>
                      <span>imp {(s.importance_score * 100).toFixed(0)}%</span>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
