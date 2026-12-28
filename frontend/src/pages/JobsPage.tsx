import React, { useState } from 'react';
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { Plus } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Job, Paginated } from '../types/api';
import { Field } from '../components/Field';
import { Modal } from '../components/Modal';
import { Pagination } from '../components/Pagination';
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, SuccessMessage } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { useI18n } from '../i18n/I18nContext';
import { splitList } from '../lib/splitList';

const PAGE_SIZE = 15;
const STATUSES = ['open', 'draft', 'paused', 'closed'] as const;

const STATUS_STYLE: Record<string, string> = {
  open: 'bg-emerald-100 text-emerald-900 dark:bg-emerald-900/50 dark:text-emerald-200',
  paused: 'bg-amber-100 text-amber-900 dark:bg-amber-900/50 dark:text-amber-200',
};

const NewJobModal: React.FC<{ onClose: () => void; onCreated: () => void }> = ({ onClose, onCreated }) => {
  const { t, errorText } = useI18n();
  const qc = useQueryClient();
  const [form, setForm] = useState({ title: '', department: '', years: '', required: '', preferred: '', description: '' });
  const set = (key: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
    setForm((prev) => ({ ...prev, [key]: e.target.value }));

  const createMutation = useMutation({
    mutationFn: () =>
      apiRequest<Job>('/jobs', {
        method: 'POST',
        body: JSON.stringify({
          title: form.title.trim(),
          department: form.department.trim() || null,
          min_experience_years: Number(form.years) || 0,
          description: form.description,
          requirements: [
            ...splitList(form.required).map((raw_skill) => ({ raw_skill, requirement_type: 'required', weight: 1.5 })),
            ...splitList(form.preferred).map((raw_skill) => ({ raw_skill, requirement_type: 'preferred', weight: 0.8 })),
          ],
        }),
      }),
    onSuccess: () => {
      for (const key of ['jobs', 'overview', 'picker']) void qc.invalidateQueries({ queryKey: [key] });
      onCreated();
    },
  });

  return (
    <Modal title={t('jobs.newTitle')} onClose={onClose}>
      <form
        className="space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          createMutation.mutate();
        }}
      >
        {createMutation.error && <ErrorAlert message={errorText(createMutation.error)} />}
        <Field label={t('jobs.titleField')} required>
          {(f) => <input {...f} className="input-field" minLength={2} maxLength={200} value={form.title} onChange={set('title')} />}
        </Field>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label={t('jobs.department')}>
            {(f) => <input {...f} className="input-field" maxLength={120} value={form.department} onChange={set('department')} />}
          </Field>
          <Field label={t('jobs.minExperience')}>
            {(f) => <input {...f} type="number" min={0} max={40} step="0.5" className="input-field" value={form.years} onChange={set('years')} />}
          </Field>
        </div>
        <Field label={t('jobs.requiredInput')}>
          {(f) => <input {...f} className="input-field" value={form.required} onChange={set('required')} />}
        </Field>
        <Field label={t('jobs.preferredInput')}>
          {(f) => <input {...f} className="input-field" value={form.preferred} onChange={set('preferred')} />}
        </Field>
        <Field label={t('jobs.description')}>
          {(f) => <textarea {...f} rows={3} maxLength={8000} className="input-field" value={form.description} onChange={set('description')} />}
        </Field>
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-secondary" onClick={onClose}>
            {t('common.cancel')}
          </button>
          <button type="submit" className="btn-primary" disabled={createMutation.isPending}>
            {t(createMutation.isPending ? 'common.saving' : 'jobs.create')}
          </button>
        </div>
      </form>
    </Modal>
  );
};

export const JobsPage: React.FC = () => {
  const { t, number, errorText } = useI18n();
  const { hasPermission } = useAuth();
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [offset, setOffset] = useState(0);
  const [showModal, setShowModal] = useState(false);
  const [created, setCreated] = useState(false);
  const term = useDebouncedValue(search.trim());

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['jobs', term, statusFilter, offset],
    queryFn: () => {
      const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
      if (term) params.set('search', term);
      if (statusFilter) params.set('status', statusFilter);
      return apiRequest<Paginated<Job>>(`/jobs?${params.toString()}`);
    },
    placeholderData: keepPreviousData,
  });

  const statusLabel = (status: string) =>
    (STATUSES as readonly string[]).includes(status) ? t(`jobs.status.${status as (typeof STATUSES)[number]}`) : status;

  return (
    <div className="space-y-6">
      <PageHeader
        title={t('nav.jobs')}
        subtitle={t('jobs.subtitle')}
        action={
          hasPermission('jobs:write') && (
            <button
              type="button"
              className="btn-primary"
              onClick={() => {
                setCreated(false);
                setShowModal(true);
              }}
            >
              <Plus aria-hidden className="h-4 w-4" /> {t('jobs.create')}
            </button>
          )
        }
      />

      <SuccessMessage>{created && t('jobs.created')}</SuccessMessage>

      <div className="flex flex-wrap gap-3">
        <Field label={t('jobs.search')} className="max-w-md flex-1">
          {(f) => (
            <input
              {...f}
              type="search"
              className="input-field"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setOffset(0);
              }}
            />
          )}
        </Field>
        <Field label={t('jobs.statusFilter')} className="w-40">
          {(f) => (
            <select
              {...f}
              className="input-field"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">{t('jobs.allStatuses')}</option>
              {STATUSES.map((status) => (
                <option key={status} value={status}>
                  {statusLabel(status)}
                </option>
              ))}
            </select>
          )}
        </Field>
      </div>

      {isLoading && <LoadingSkeleton rows={5} />}
      {error && <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />}
      {data && data.items.length === 0 && (
        <EmptyState title={t('jobs.emptyTitle')} description={t('jobs.emptyBody')} />
      )}

      {data && data.items.length > 0 && (
        <>
          <ul className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {data.items.map((job) => (
              <li key={job.id}>
                <Link to={`/jobs/${job.id}`} className="card block h-full transition hover:border-brand-500">
                  <div className="flex items-start justify-between gap-2">
                    <h2 className="font-semibold">
                      <bdi>{job.title}</bdi>
                    </h2>
                    <span
                      className={`badge ${STATUS_STYLE[job.status] ?? 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200'}`}
                    >
                      {statusLabel(job.status)}
                    </span>
                  </div>
                  <p className="text-muted mt-1 text-xs">
                    <bdi>{job.department || t('jobs.general')}</bdi> ·{' '}
                    {t('jobs.minYears', { count: number(job.min_experience_years) })} · {job.seniority_level}
                  </p>
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {job.requirements.slice(0, 6).map((r) => (
                      <span
                        key={r.id}
                        className={`badge ${
                          r.requirement_type === 'required'
                            ? 'bg-brand-50 text-brand-700 dark:bg-brand-600/20 dark:text-brand-200'
                            : 'bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300'
                        }`}
                      >
                        {r.normalized_skill}
                      </span>
                    ))}
                  </div>
                </Link>
              </li>
            ))}
          </ul>
          <Pagination total={data.total} offset={offset} pageSize={PAGE_SIZE} onChange={setOffset} />
        </>
      )}

      {showModal && (
        <NewJobModal
          onClose={() => setShowModal(false)}
          onCreated={() => {
            setShowModal(false);
            setCreated(true);
          }}
        />
      )}
    </div>
  );
};
