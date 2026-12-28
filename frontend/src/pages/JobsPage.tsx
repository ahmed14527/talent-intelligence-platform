import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { Plus, Search } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Job, Paginated } from '../types/api';
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const JobsPage: React.FC = () => {
  const qc = useQueryClient();
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [offset, setOffset] = useState(0);
  const [showModal, setShowModal] = useState(false);

  const [title, setTitle] = useState('');
  const [department, setDepartment] = useState('AI Engineering');
  const [minYears, setMinYears] = useState('4');
  const [reqSkills, setReqSkills] = useState('Python, PyTorch, Docker, FastAPI');
  const [prefSkills, setPrefSkills] = useState('Kubernetes, MLflow');
  const [description, setDescription] = useState('');

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['jobs', search, statusFilter, offset],
    queryFn: () => {
      const params = new URLSearchParams({ limit: '15', offset: String(offset) });
      if (search.trim()) params.set('search', search.trim());
      if (statusFilter) params.set('status', statusFilter);
      return apiRequest<Paginated<Job>>(`/jobs?${params.toString()}`);
    },
  });

  const createMutation = useMutation({
    mutationFn: () =>
      apiRequest<Job>('/jobs', {
        method: 'POST',
        body: JSON.stringify({
          title,
          department,
          min_experience_years: Number(minYears) || 0,
          description,
          requirements: [
            ...reqSkills
              .split(/[,;\n•]+/)
              .map((s) => s.trim())
              .filter(Boolean)
              .map((raw_skill) => ({ raw_skill, requirement_type: 'required', weight: 1.5 })),
            ...prefSkills
              .split(/[,;\n•]+/)
              .map((s) => s.trim())
              .filter(Boolean)
              .map((raw_skill) => ({ raw_skill, requirement_type: 'preferred', weight: 0.8 })),
          ],
        }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['jobs'] });
      void qc.invalidateQueries({ queryKey: ['overview'] });
      setShowModal(false);
      setTitle('');
      setDescription('');
    },
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Jobs</h1>
          <p className="text-sm text-slate-500">Define job requirements with required vs. preferred taxonomy skills.</p>
        </div>
        <button className="btn-primary" onClick={() => setShowModal(true)}>
          <Plus className="h-4 w-4" /> Create Job
        </button>
      </div>

      <div className="flex flex-wrap gap-3">
        <div className="relative max-w-md flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            className="input-field pl-9"
            placeholder="Search job title or department..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setOffset(0);
            }}
          />
        </div>
        <select className="input-field w-40" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="">All statuses</option>
          <option value="open">Open</option>
          <option value="draft">Draft</option>
          <option value="paused">Paused</option>
          <option value="closed">Closed</option>
        </select>
      </div>

      {isLoading && <LoadingSkeleton rows={5} />}
      {error && <ErrorAlert message={(error as Error).message} onRetry={() => void refetch()} />}
      {data && data.items.length === 0 && (
        <EmptyState title="No jobs yet" description="Create a job posting to score and rank candidates." />
      )}

      {data && data.items.length > 0 && (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {data.items.map((job) => (
            <Link key={job.id} to={`/jobs/${job.id}`} className="card block transition hover:border-brand-500">
              <div className="flex items-start justify-between gap-2">
                <h2 className="font-semibold">{job.title}</h2>
                <span className="badge bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200">
                  {job.status}
                </span>
              </div>
              <p className="mt-1 text-xs text-slate-500">
                {job.department || 'General'} · Min {job.min_experience_years} yrs · {job.seniority_level}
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
          ))}
        </div>
      )}

      {showModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4">
          <div className="card w-full max-w-lg space-y-4">
            <h2 className="text-lg font-bold">New Job Description</h2>
            {createMutation.error && <ErrorAlert message={(createMutation.error as Error).message} />}
            <input className="input-field" placeholder="Job title *" value={title} onChange={(e) => setTitle(e.target.value)} />
            <div className="grid gap-3 sm:grid-cols-2">
              <input className="input-field" placeholder="Department" value={department} onChange={(e) => setDepartment(e.target.value)} />
              <input className="input-field" type="number" step="0.5" placeholder="Min experience years" value={minYears} onChange={(e) => setMinYears(e.target.value)} />
            </div>
            <input className="input-field" placeholder="Required skills (comma-separated)" value={reqSkills} onChange={(e) => setReqSkills(e.target.value)} />
            <input className="input-field" placeholder="Preferred skills (comma-separated)" value={prefSkills} onChange={(e) => setPrefSkills(e.target.value)} />
            <textarea className="input-field" rows={3} placeholder="Description" value={description} onChange={(e) => setDescription(e.target.value)} />
            <div className="flex justify-end gap-2">
              <button className="btn-secondary" onClick={() => setShowModal(false)}>Cancel</button>
              <button className="btn-primary" disabled={!title.trim() || createMutation.isPending} onClick={() => createMutation.mutate()}>
                Create Job
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
