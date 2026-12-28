import React, { useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useParams } from 'react-router-dom';
import { Trash2, Upload } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate } from '../types/api';
import { ConfirmDialog } from '../components/Modal';
import { ErrorAlert, LoadingSkeleton, Notice, SuccessMessage } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useI18n } from '../i18n/I18nContext';

interface UploadResult {
  extracted_skills_count: number;
  estimated_years_experience: number;
  detected_education: string;
  security_warnings: string[];
}

export const CandidateProfilePage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const qc = useQueryClient();
  const { t, number, errorText } = useI18n();
  const { hasPermission } = useAuth();
  const fileInput = useRef<HTMLInputElement>(null);
  const [confirming, setConfirming] = useState(false);

  const { data: cand, isLoading, error, refetch } = useQuery({
    queryKey: ['candidate', id],
    queryFn: () => apiRequest<Candidate>(`/candidates/${id}`),
    enabled: Boolean(id),
  });

  const refresh = () => {
    for (const key of [['candidate', id], ['candidates'], ['picker'], ['picker-item']]) {
      void qc.invalidateQueries({ queryKey: key });
    }
  };

  const uploadMutation = useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append('file', file);
      return apiRequest<UploadResult>(`/candidates/${id}/resume`, { method: 'POST', body: form });
    },
    onSuccess: refresh,
  });

  const anonymizeMutation = useMutation({
    mutationFn: () => apiRequest(`/candidates/${id}?hard_delete=false`, { method: 'DELETE' }),
    onSuccess: () => {
      setConfirming(false);
      uploadMutation.reset();
      refresh();
    },
  });

  if (isLoading) return <LoadingSkeleton rows={5} />;
  if (error) return <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />;
  if (!cand) return null;

  const uploaded = uploadMutation.data;

  return (
    <div className="space-y-6">
      <div className="card flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-bold">
              <bdi>{cand.full_name}</bdi>
            </h1>
            <span className="badge bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {t('profile.version', { version: cand.version })}
            </span>
            {cand.is_anonymized && (
              <span className="badge bg-rose-100 text-rose-800">{t('profile.anonymized')}</span>
            )}
          </div>
          <p className="text-muted mt-1 text-sm">
            <bdi>{cand.current_role || t('profile.roleUnknown')}</bdi> ·{' '}
            {t('profile.yearsExperience', { count: number(cand.years_experience, 1) })}
            {cand.location && (
              <>
                {' '}
                · <bdi>{cand.location}</bdi>
              </>
            )}
          </p>
          {cand.email && <p className="text-muted mt-1 text-xs">{cand.email}</p>}
        </div>

        {!cand.is_anonymized && (
          <div className="flex flex-wrap items-start gap-2">
            {hasPermission('candidates:write') && (
              <div>
                <button
                  type="button"
                  className="btn-primary"
                  disabled={uploadMutation.isPending}
                  aria-describedby="upload-hint"
                  onClick={() => fileInput.current?.click()}
                >
                  <Upload aria-hidden className="h-4 w-4" />
                  {t(uploadMutation.isPending ? 'profile.uploading' : 'profile.upload')}
                </button>
                <input
                  ref={fileInput}
                  type="file"
                  accept=".txt,.pdf,.docx"
                  className="hidden"
                  aria-label={t('profile.upload')}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = ''; // Lets the same file be chosen again after an error
                    if (file) uploadMutation.mutate(file);
                  }}
                />
                <p id="upload-hint" className="text-muted mt-1 text-xs">
                  {t('profile.uploadHint')}
                </p>
              </div>
            )}
            {hasPermission('candidates:delete') && (
              <button
                type="button"
                className="btn-secondary text-rose-700 dark:text-rose-300"
                onClick={() => setConfirming(true)}
              >
                <Trash2 aria-hidden className="h-4 w-4" /> {t('profile.anonymize')}
              </button>
            )}
          </div>
        )}
      </div>

      {uploadMutation.error && <ErrorAlert message={errorText(uploadMutation.error)} />}
      <SuccessMessage>
        {uploaded &&
          t('profile.parsed', {
            skills: uploaded.extracted_skills_count,
            years: uploaded.estimated_years_experience,
            education: uploaded.detected_education,
          })}
      </SuccessMessage>
      {uploaded && uploaded.security_warnings.length > 0 && (
        <Notice tone="warning">
          {t('profile.warnings')}
          <ul className="list-disc ps-5" dir="auto">
            {uploaded.security_warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Notice>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="card space-y-4 lg:col-span-2">
          <h2 className="text-base font-semibold">{t('profile.summary')}</h2>
          <p dir="auto" className="whitespace-pre-line text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            {cand.summary || t('profile.noSummary')}
          </p>

          <h2 className="pt-2 text-base font-semibold">{t('profile.history')}</h2>
          {cand.experiences.length === 0 ? (
            <p className="text-muted text-xs">{t('profile.noHistory')}</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {cand.experiences.map((exp) => (
                <li key={exp.id} dir="auto" className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                  <div className="font-medium">
                    {exp.company ? t('profile.at', { title: exp.title, company: exp.company }) : exp.title}
                  </div>
                  <p className="text-muted mt-1 text-xs">{exp.description}</p>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="card space-y-4">
          <h2 className="text-base font-semibold">{t('profile.skills', { count: cand.skills.length })}</h2>
          {cand.skills.length === 0 ? (
            <p className="text-muted text-xs">{t('profile.noSkills')}</p>
          ) : (
            <ul className="flex flex-wrap gap-2">
              {cand.skills.map((s) => (
                <li key={s.id} className="rounded-lg border border-slate-200 px-2.5 py-1 text-xs dark:border-slate-700">
                  <span className="font-medium">{s.normalized_name}</span>
                  {s.taxonomy_id && <span className="text-muted ms-1">({s.taxonomy_id})</span>}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {confirming && (
        <ConfirmDialog
          title={t('profile.anonymizeTitle')}
          body={t('profile.anonymizeBody', { name: cand.full_name })}
          confirmLabel={t('profile.anonymize')}
          pending={anonymizeMutation.isPending}
          error={anonymizeMutation.error}
          onConfirm={() => anonymizeMutation.mutate()}
          onClose={() => setConfirming(false)}
        />
      )}
    </div>
  );
};
