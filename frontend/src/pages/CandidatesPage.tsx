import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { Plus, Search } from 'lucide-react';
import { apiRequest } from '../api/client';
import type { Candidate, Paginated } from '../types/api';
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const CandidatesPage: React.FC = () => {
  const qc = useQueryClient();
  const [search, setSearch] = useState('');
  const [offset, setOffset] = useState(0);
  const limit = 15;
  const [showModal, setShowModal] = useState(false);

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [role, setRole] = useState('');
  const [years, setYears] = useState('3');
  const [skillsCsv, setSkillsCsv] = useState('Python, PyTorch, FastAPI, PostgreSQL');
  const [summary, setSummary] = useState('');

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['candidates', search, offset],
    queryFn: () => {
      const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
      if (search.trim()) params.set('search', search.trim());
      return apiRequest<Paginated<Candidate>>(`/candidates?${params.toString()}`);
    },
  });

  const createMutation = useMutation({
    mutationFn: () =>
      apiRequest<Candidate>('/candidates', {
        method: 'POST',
        body: JSON.stringify({
          full_name: fullName,
          email: email || null,
          current_role: role || null,
          years_experience: Number(years) || 0,
          summary,
          skills: skillsCsv
            .split(/[,;\n•]+/)
            .map((s) => s.trim())
            .filter(Boolean)
            .map((raw_name) => ({ raw_name })),
        }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['candidates'] });
      void qc.invalidateQueries({ queryKey: ['overview'] });
      setShowModal(false);
      setFullName('');
      setEmail('');
      setRole('');
      setSummary('');
    },
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Candidates</h1>
          <p className="text-sm text-slate-500">Manage candidate profiles, taxonomy-normalized skills, and resumes.</p>
        </div>
        <button className="btn-primary" onClick={() => setShowModal(true)}>
          <Plus className="h-4 w-4" /> Add Candidate
        </button>
      </div>

      <div className="flex items-center gap-3">
        <div className="relative max-w-md flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            className="input-field pl-9"
            placeholder="Search by name, role, or summary..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setOffset(0);
            }}
          />
        </div>
      </div>

      {isLoading && <LoadingSkeleton rows={5} />}
      {error && <ErrorAlert message={(error as Error).message} onRetry={() => void refetch()} />}

      {data && data.items.length === 0 && (
        <EmptyState
          title="No candidates found"
          description="Create a candidate profile or upload resumes to begin semantic matching and ranking."
        />
      )}

      {data && data.items.length > 0 && (
        <div className="card overflow-x-auto p-0">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-200 bg-slate-50 text-xs uppercase text-slate-500 dark:border-slate-800 dark:bg-slate-800/50">
              <tr>
                <th className="px-4 py-3">Candidate</th>
                <th className="px-4 py-3">Current Role</th>
                <th className="px-4 py-3">Experience</th>
                <th className="px-4 py-3">Normalized Skills</th>
                <th className="px-4 py-3">Origin</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {data.items.map((c) => (
                <tr key={c.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="px-4 py-3 font-medium">
                    <Link to={`/candidates/${c.id}`} className="text-brand-600 hover:underline dark:text-brand-400">
                      {c.full_name}
                    </Link>
                  </td>
                  <td className="px-4 py-3 text-slate-600 dark:text-slate-300">{c.current_role || '—'}</td>
                  <td className="px-4 py-3">{c.years_experience.toFixed(1)} yrs</td>
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap gap-1">
                      {c.skills.slice(0, 5).map((s) => (
                        <span key={s.id} className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                          {s.normalized_name}
                        </span>
                      ))}
                      {c.skills.length > 5 && (
                        <span className="text-xs text-slate-400">+{c.skills.length - 5}</span>
                      )}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <span
                      className={`badge ${
                        c.data_origin === 'synthetic'
                          ? 'bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200'
                          : 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200'
                      }`}
                    >
                      {c.data_origin}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="flex items-center justify-between border-t border-slate-200 px-4 py-3 text-xs text-slate-500 dark:border-slate-800">
            <span>
              Showing {offset + 1}–{Math.min(offset + limit, data.total)} of {data.total}
            </span>
            <div className="flex gap-2">
              <button className="btn-secondary py-1 text-xs" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}>
                Previous
              </button>
              <button className="btn-secondary py-1 text-xs" disabled={offset + limit >= data.total} onClick={() => setOffset(offset + limit)}>
                Next
              </button>
            </div>
          </div>
        </div>
      )}

      {showModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4">
          <div className="card w-full max-w-lg space-y-4">
            <h2 className="text-lg font-bold">New Candidate Profile</h2>
            {createMutation.error && <ErrorAlert message={(createMutation.error as Error).message} />}
            <div className="grid gap-3 sm:grid-cols-2">
              <input className="input-field" placeholder="Full name *" value={fullName} onChange={(e) => setFullName(e.target.value)} />
              <input className="input-field" placeholder="Email" value={email} onChange={(e) => setEmail(e.target.value)} />
              <input className="input-field" placeholder="Current role" value={role} onChange={(e) => setRole(e.target.value)} />
              <input className="input-field" type="number" step="0.5" placeholder="Years experience" value={years} onChange={(e) => setYears(e.target.value)} />
            </div>
            <input className="input-field" placeholder="Skills (comma-separated)" value={skillsCsv} onChange={(e) => setSkillsCsv(e.target.value)} />
            <textarea className="input-field" rows={3} placeholder="Professional summary" value={summary} onChange={(e) => setSummary(e.target.value)} />
            <div className="flex justify-end gap-2">
              <button className="btn-secondary" onClick={() => setShowModal(false)}>Cancel</button>
              <button className="btn-primary" disabled={!fullName.trim() || createMutation.isPending} onClick={() => createMutation.mutate()}>
                {createMutation.isPending ? 'Saving...' : 'Create Candidate'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
