import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useParams } from 'react-router-dom';
import { ShieldAlert, Trash2, Upload } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate } from '../types/api';
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const CandidateProfilePage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const qc = useQueryClient();
  const [uploadResult, setUploadResult] = useState<string | null>(null);
  const [uploadWarnings, setUploadWarnings] = useState<string[]>([]);

  const { data: cand, isLoading, error, refetch } = useQuery({
    queryKey: ['candidate', id],
    queryFn: () => apiRequest<Candidate>(`/candidates/${id}`),
    enabled: Boolean(id),
  });

  const uploadMutation = useMutation({
    mutationFn: async (file: File) => {
      const form = new FormData();
      form.append('file', file);
      return apiRequest<{
        extracted_skills_count: number;
        estimated_years_experience: number;
        detected_education: string;
        security_warnings: string[];
      }>(`/candidates/${id}/resume`, { method: 'POST', body: form });
    },
    onSuccess: (res) => {
      setUploadResult(
        `Parsed resume: ${res.extracted_skills_count} taxonomy skills, ~${res.estimated_years_experience} yrs exp, ${res.detected_education}.`
      );
      setUploadWarnings(res.security_warnings || []);
      void qc.invalidateQueries({ queryKey: ['candidate', id] });
    },
  });

  const anonymizeMutation = useMutation({
    mutationFn: () => apiRequest(`/candidates/${id}?hard_delete=false`, { method: 'DELETE' }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['candidate', id] }),
  });

  if (isLoading) return <LoadingSkeleton rows={5} />;
  if (error) return <ErrorAlert message={(error as Error).message} onRetry={() => void refetch()} />;
  if (!cand) return null;

  return (
    <div className="space-y-6">
      <div className="card flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold">{cand.full_name}</h1>
            <span className="badge bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              v{cand.version}
            </span>
            {cand.is_anonymized && (
              <span className="badge bg-rose-100 text-rose-800">PII Anonymized</span>
            )}
          </div>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            {cand.current_role || 'Role not specified'} · {cand.years_experience.toFixed(1)} years experience
            {cand.location ? ` · ${cand.location}` : ''}
          </p>
          {cand.email && <p className="mt-1 text-xs text-slate-500">{cand.email}</p>}
        </div>

        <div className="flex flex-wrap gap-2">
          <label className="btn-primary cursor-pointer">
            <Upload className="h-4 w-4" />
            Upload Resume (.txt/.pdf/.docx)
            <input
              type="file"
              accept=".txt,.pdf,.docx"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) uploadMutation.mutate(file);
              }}
            />
          </label>
          <button
            className="btn-secondary text-rose-600"
            disabled={cand.is_anonymized || anonymizeMutation.isPending}
            onClick={() => anonymizeMutation.mutate()}
          >
            <Trash2 className="h-4 w-4" /> Anonymize PII
          </button>
        </div>
      </div>

      {uploadMutation.error && <ErrorAlert message={(uploadMutation.error as Error).message} />}
      {uploadResult && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200">
          {uploadResult}
        </div>
      )}
      {uploadWarnings.length > 0 && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-800 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          <ShieldAlert className="h-5 w-5" />
          {uploadWarnings.join(' ')}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="card lg:col-span-2 space-y-4">
          <h2 className="text-base font-semibold">Professional Summary</h2>
          <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            {cand.summary || 'No summary provided yet.'}
          </p>

          <h3 className="pt-2 text-sm font-semibold">Experience History</h3>
          {cand.experiences.length === 0 ? (
            <p className="text-xs text-slate-500">No structured work experiences recorded.</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {cand.experiences.map((exp) => (
                <li key={exp.id} className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                  <div className="font-medium">{exp.title} {exp.company && `@ ${exp.company}`}</div>
                  <p className="mt-1 text-xs text-slate-500">{exp.description}</p>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="card space-y-4">
          <h2 className="text-base font-semibold">ESCO / O*NET Normalized Skills ({cand.skills.length})</h2>
          <div className="flex flex-wrap gap-2">
            {cand.skills.map((s) => (
              <div
                key={s.id}
                className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs dark:border-slate-700"
              >
                <span className="font-medium">{s.normalized_name}</span>
                {s.taxonomy_id && <span className="ml-1 text-[10px] text-slate-400">({s.taxonomy_id})</span>}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
