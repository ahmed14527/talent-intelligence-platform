import React, { useState } from 'react';
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { Plus } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate, Paginated } from '../types/api';
import { Field } from '../components/Field';
import { Modal } from '../components/Modal';
import { OriginBadge } from '../components/OriginBadge';
import { Pagination } from '../components/Pagination';
import { EmptyState, ErrorAlert, LoadingSkeleton, PageHeader, SuccessMessage } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useDebouncedValue } from '../hooks/useDebouncedValue';
import { useI18n } from '../i18n/I18nContext';
import { splitList } from '../lib/splitList';

const PAGE_SIZE = 15;

const NewCandidateModal: React.FC<{ onClose: () => void; onCreated: () => void }> = ({ onClose, onCreated }) => {
  const { t, errorText } = useI18n();
  const qc = useQueryClient();
  const [form, setForm] = useState({ fullName: '', email: '', role: '', years: '', skills: '', summary: '' });
  const set = (key: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) =>
    setForm((prev) => ({ ...prev, [key]: e.target.value }));

  const createMutation = useMutation({
    mutationFn: () =>
      apiRequest<Candidate>('/candidates', {
        method: 'POST',
        body: JSON.stringify({
          full_name: form.fullName.trim(),
          email: form.email.trim() || null,
          current_role: form.role.trim() || null,
          years_experience: Number(form.years) || 0,
          summary: form.summary,
          skills: splitList(form.skills).map((raw_name) => ({ raw_name })),
        }),
      }),
    onSuccess: () => {
      for (const key of ['candidates', 'overview', 'picker']) void qc.invalidateQueries({ queryKey: [key] });
      onCreated();
    },
  });

  return (
    <Modal title={t('candidates.newTitle')} onClose={onClose}>
      <form
        className="space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          createMutation.mutate();
        }}
      >
        {createMutation.error && <ErrorAlert message={errorText(createMutation.error)} />}
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label={t('candidates.fullName')} required>
            {(f) => <input {...f} className="input-field" maxLength={200} pattern=".*\S.*" value={form.fullName} onChange={set('fullName')} />}
          </Field>
          <Field label={t('candidates.email')}>
            {(f) => <input {...f} type="email" dir="ltr" className="input-field" value={form.email} onChange={set('email')} />}
          </Field>
          <Field label={t('candidates.role')}>
            {(f) => <input {...f} className="input-field" maxLength={160} value={form.role} onChange={set('role')} />}
          </Field>
          <Field label={t('candidates.yearsExperience')}>
            {(f) => <input {...f} type="number" min={0} max={60} step="0.5" className="input-field" value={form.years} onChange={set('years')} />}
          </Field>
        </div>
        <Field label={t('candidates.skillsInput')}>
          {(f) => <input {...f} className="input-field" value={form.skills} onChange={set('skills')} />}
        </Field>
        <Field label={t('candidates.summary')}>
          {(f) => <textarea {...f} rows={3} maxLength={6000} className="input-field" value={form.summary} onChange={set('summary')} />}
        </Field>
        <div className="flex justify-end gap-2">
          <button type="button" className="btn-secondary" onClick={onClose}>
            {t('common.cancel')}
          </button>
          <button type="submit" className="btn-primary" disabled={createMutation.isPending}>
            {t(createMutation.isPending ? 'common.saving' : 'candidates.create')}
          </button>
        </div>
      </form>
    </Modal>
  );
};

export const CandidatesPage: React.FC = () => {
  const { t, number, errorText } = useI18n();
  const { hasPermission } = useAuth();
  const [search, setSearch] = useState('');
  const [offset, setOffset] = useState(0);
  const [showModal, setShowModal] = useState(false);
  const [created, setCreated] = useState(false);
  const term = useDebouncedValue(search.trim());

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['candidates', term, offset],
    queryFn: () => {
      const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
      if (term) params.set('search', term);
      return apiRequest<Paginated<Candidate>>(`/candidates?${params.toString()}`);
    },
    placeholderData: keepPreviousData,
  });

  return (
    <div className="space-y-6">
      <PageHeader
        title={t('nav.candidates')}
        subtitle={t('candidates.subtitle')}
        action={
          hasPermission('candidates:write') && (
            <button
              type="button"
              className="btn-primary"
              onClick={() => {
                setCreated(false);
                setShowModal(true);
              }}
            >
              <Plus aria-hidden className="h-4 w-4" /> {t('candidates.add')}
            </button>
          )
        }
      />

      <SuccessMessage>{created && t('candidates.created')}</SuccessMessage>

      <Field label={t('candidates.search')} className="max-w-md">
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

      {isLoading && <LoadingSkeleton rows={5} />}
      {error && <ErrorAlert message={errorText(error)} onRetry={() => void refetch()} />}
      {data && data.items.length === 0 && (
        <EmptyState title={t('candidates.emptyTitle')} description={t('candidates.emptyBody')} />
      )}

      {data && data.items.length > 0 && (
        <div className="card p-0">
          <div className="overflow-x-auto">
            <table className="w-full text-start text-sm">
              <caption className="sr-only">{t('nav.candidates')}</caption>
              <thead className="border-b border-slate-200 bg-slate-50 text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-300">
                <tr>
                  {(['name', 'role', 'experience', 'skills', 'origin'] as const).map((column) => (
                    <th key={column} scope="col" className="px-4 py-3 text-start">
                      {t(`candidates.${column}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {data.items.map((c) => (
                  <tr key={c.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <th scope="row" className="px-4 py-3 text-start font-medium">
                      <Link to={`/candidates/${c.id}`} className="text-brand-600 underline-offset-2 hover:underline dark:text-brand-400">
                        <bdi>{c.full_name}</bdi>
                      </Link>
                    </th>
                    <td className="px-4 py-3 text-slate-600 dark:text-slate-300">
                      <bdi>{c.current_role || '—'}</bdi>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3">
                      {t('common.years', { count: number(c.years_experience, 1) })}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex flex-wrap gap-1">
                        {c.skills.slice(0, 5).map((s) => (
                          <span key={s.id} className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                            {s.normalized_name}
                          </span>
                        ))}
                        {c.skills.length > 5 && (
                          <span className="text-muted text-xs">{t('candidates.moreSkills', { count: c.skills.length - 5 })}</span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <OriginBadge origin={c.data_origin} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination total={data.total} offset={offset} pageSize={PAGE_SIZE} onChange={setOffset} />
        </div>
      )}

      {showModal && (
        <NewCandidateModal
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
