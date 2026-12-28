import React, { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Compass, Info } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate, CareerPathResponse, Paginated } from '../types/api';
import { ErrorAlert } from '../components/StateViews';

export const CareerPathPage: React.FC = () => {
  const [candidateId, setCandidateId] = useState('');
  const [result, setResult] = useState<CareerPathResponse | null>(null);

  const candsQ = useQuery({
    queryKey: ['candidates-cp'],
    queryFn: () => apiRequest<Paginated<Candidate>>('/candidates?limit=100'),
  });

  const recMutation = useMutation({
    mutationFn: () =>
      apiRequest<CareerPathResponse>('/recommendations/career-path', {
        method: 'POST',
        body: JSON.stringify({ candidate_id: candidateId, top_k: 5 }),
      }),
    onSuccess: (res) => setResult(res),
  });

  const chartData =
    result?.recommendations.map((r) => ({
      role: r.role_title.slice(0, 22),
      score: Number((r.recommendation_score * 100).toFixed(1)),
      alignment: Number((r.current_skill_alignment * 100).toFixed(1)),
    })) || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Career Path Recommendations (Model D)</h1>
        <p className="text-sm text-slate-500">
          Multi-label PyTorch recommender surfacing next/lateral role categories and required skill transitions.
        </p>
      </div>

      <div className="card flex flex-wrap gap-3">
        <select className="input-field max-w-md flex-1" value={candidateId} onChange={(e) => setCandidateId(e.target.value)}>
          <option value="">Select Candidate...</option>
          {candsQ.data?.items.map((c) => (
            <option key={c.id} value={c.id}>
              {c.full_name} ({c.current_role || 'Candidate'})
            </option>
          ))}
        </select>
        <button className="btn-primary" disabled={!candidateId || recMutation.isPending} onClick={() => recMutation.mutate()}>
          <Compass className="h-4 w-4" />
          {recMutation.isPending ? 'Computing...' : 'Recommend Career Paths'}
        </button>
      </div>

      {recMutation.error && <ErrorAlert message={(recMutation.error as Error).message} />}

      {result && (
        <div className="space-y-4">
          <div className="flex items-start gap-2 rounded-xl border border-indigo-200 bg-indigo-50 p-3 text-xs text-indigo-900 dark:border-indigo-900 dark:bg-indigo-950/40 dark:text-indigo-200">
            <Info className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{result.disclaimer}</span>
          </div>

          <div className="card h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                <XAxis dataKey="role" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} />
                <Tooltip />
                <Bar dataKey="score" name="Recommendation Score (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="alignment" name="Current Core Skill Alignment (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {result.recommendations.map((r) => (
              <div key={r.role_category} className="card space-y-2">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="font-semibold">{r.role_title}</h3>
                    <span className="text-xs text-slate-400">{r.onet_code}</span>
                  </div>
                  <span className="badge bg-brand-50 text-brand-700 dark:bg-brand-600/20 dark:text-brand-200">
                    Score {(r.recommendation_score * 100).toFixed(1)}
                  </span>
                </div>
                <p className="text-xs text-slate-500">
                  Required skill transitions:{' '}
                  {r.required_skill_transitions.length > 0
                    ? r.required_skill_transitions.join(', ')
                    : 'All core skills currently satisfied'}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
