import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import { useAuth } from '../context/AuthContext';
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews';

interface OrgData {
  id: string;
  name: string;
  slug: string;
  data_retention_days: number;
}
interface Member {
  id: string;
  email: string;
  full_name: string;
  role: string;
}
interface AuditItem {
  id: string;
  action: string;
  resource_type: string;
  created_at: string;
}

export const SettingsPage: React.FC = () => {
  const qc = useQueryClient();
  const { hasPermission } = useAuth();
  const [retention, setRetention] = useState('');
  const [memberEmail, setMemberEmail] = useState('');
  const [memberName, setMemberName] = useState('');
  const [memberPass, setMemberPass] = useState('');
  const [memberRole, setMemberRole] = useState('recruiter');

  const orgQ = useQuery({ queryKey: ['org'], queryFn: () => apiRequest<OrgData>('/organizations/current') });
  const membersQ = useQuery({ queryKey: ['members'], queryFn: () => apiRequest<Member[]>('/organizations/members') });
  const auditQ = useQuery({
    queryKey: ['audit'],
    queryFn: () => apiRequest<AuditItem[]>('/organizations/audit-events?limit=25'),
    enabled: hasPermission('audit:read'),
  });

  const updateOrgMutation = useMutation({
    mutationFn: () =>
      apiRequest('/organizations/current', {
        method: 'PATCH',
        body: JSON.stringify({ data_retention_days: Number(retention) }),
      }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['org'] }),
  });

  const addMemberMutation = useMutation({
    mutationFn: () =>
      apiRequest('/organizations/members', {
        method: 'POST',
        body: JSON.stringify({
          email: memberEmail,
          full_name: memberName,
          password: memberPass,
          role: memberRole,
        }),
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['members'] });
      setMemberEmail('');
      setMemberName('');
      setMemberPass('');
    },
  });

  if (orgQ.isLoading) return <LoadingSkeleton rows={5} />;
  if (orgQ.error) return <ErrorAlert message={(orgQ.error as Error).message} />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Organization Settings & RBAC</h1>
        <p className="text-sm text-slate-500">Manage tenant privacy retention, role-based members, and security audit trail.</p>
      </div>

      {orgQ.data && (
        <div className="card space-y-4">
          <h2 className="text-base font-semibold">{orgQ.data.name} ({orgQ.data.slug})</h2>
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <label className="mb-1 block text-xs text-slate-500">Privacy Data Retention (days)</label>
              <input
                type="number"
                min={30}
                className="input-field w-44"
                placeholder={String(orgQ.data.data_retention_days)}
                value={retention}
                onChange={(e) => setRetention(e.target.value)}
              />
            </div>
            {hasPermission('org:manage') && (
              <button
                className="btn-primary"
                disabled={!retention || updateOrgMutation.isPending}
                onClick={() => updateOrgMutation.mutate()}
              >
                Save Policy
              </button>
            )}
          </div>
        </div>
      )}

      <div className="card space-y-4">
        <h2 className="text-base font-semibold">Team Members ({membersQ.data?.length ?? 0})</h2>
        {addMemberMutation.error && <ErrorAlert message={(addMemberMutation.error as Error).message} />}
        {hasPermission('members:manage') && (
          <div className="grid gap-2 md:grid-cols-5">
            <input className="input-field" placeholder="Full name" value={memberName} onChange={(e) => setMemberName(e.target.value)} />
            <input className="input-field" placeholder="Email" value={memberEmail} onChange={(e) => setMemberEmail(e.target.value)} />
            <input className="input-field" type="password" placeholder="Password (10+)" value={memberPass} onChange={(e) => setMemberPass(e.target.value)} />
            <select className="input-field" value={memberRole} onChange={(e) => setMemberRole(e.target.value)}>
              <option value="recruiter">Recruiter</option>
              <option value="ml_engineer">ML Engineer</option>
              <option value="admin">Admin</option>
              <option value="viewer">Viewer</option>
            </select>
            <button className="btn-primary" disabled={!memberEmail || !memberPass} onClick={() => addMemberMutation.mutate()}>
              Add Member
            </button>
          </div>
        )}
        <div className="divide-y divide-slate-200 text-sm dark:divide-slate-800">
          {membersQ.data?.map((m) => (
            <div key={m.id} className="flex items-center justify-between py-2.5">
              <div>
                <div className="font-medium">{m.full_name}</div>
                <div className="text-xs text-slate-500">{m.email}</div>
              </div>
              <span className="badge bg-slate-100 uppercase text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                {m.role}
              </span>
            </div>
          ))}
        </div>
      </div>

      {auditQ.data && (
        <div className="card space-y-3">
          <h2 className="text-base font-semibold">Recent Security Audit Events</h2>
          <div className="divide-y divide-slate-200 text-xs dark:divide-slate-800">
            {auditQ.data.map((a) => (
              <div key={a.id} className="flex items-center justify-between py-2">
                <span className="font-mono font-medium">{a.action}</span>
                <span className="text-slate-500">{a.resource_type} · {new Date(a.created_at).toLocaleString()}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
