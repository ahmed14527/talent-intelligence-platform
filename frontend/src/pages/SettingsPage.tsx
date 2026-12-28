import React, { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import { Field } from '../components/Field';
import { ConfirmDialog } from '../components/Modal';
import { ErrorAlert, LoadingSkeleton, Notice, PageHeader, SuccessMessage } from '../components/StateViews';
import { useAuth } from '../context/AuthContext';
import { useI18n } from '../i18n/I18nContext';
import type { MessageKey } from '../i18n/en';

interface OrgData {
  id: string;
  name: string;
  slug: string;
  data_retention_days: number;
}
interface Member {
  id: string;
  user_id: string;
  email: string;
  full_name: string;
  role: string;
}
interface Invitation {
  id: string;
  invited_email: string;
  role: string;
  status: string;
  expires_at: string;
}
interface CreatedInvitation extends Invitation {
  invitation_token: string | null;
  email_delivered: boolean;
}
interface AuditItem {
  id: string;
  action: string;
  resource_type: string;
  created_at: string;
}

const RANK: Record<string, number> = { viewer: 10, recruiter: 20, ml_engineer: 30, admin: 40, owner: 50 };
const ASSIGNABLE = ['viewer', 'recruiter', 'ml_engineer', 'admin'];
/** Mirrors the server rule: people manage only roles below their own. */
const rolesBelow = (role: string) => ASSIGNABLE.filter((r) => RANK[r] < (RANK[role] ?? 0));

const useRoleName = () => {
  const { t } = useI18n();
  return (role: string) => (role in RANK ? t(`role.${role}` as MessageKey) : role);
};

const RetentionCard: React.FC = () => {
  const qc = useQueryClient();
  const { t, errorText } = useI18n();
  const { hasPermission } = useAuth();
  const [retention, setRetention] = useState<string | null>(null);
  const orgQ = useQuery({ queryKey: ['org'], queryFn: () => apiRequest<OrgData>('/organizations/current') });
  const updateMutation = useMutation({
    mutationFn: (days: number) =>
      apiRequest('/organizations/current', {
        method: 'PATCH',
        body: JSON.stringify({ data_retention_days: days }),
      }),
    onSuccess: async () => {
      await qc.invalidateQueries({ queryKey: ['org'] });
      setRetention(null);
    },
  });

  if (orgQ.isLoading) return <LoadingSkeleton rows={2} />;
  if (orgQ.error) return <ErrorAlert message={errorText(orgQ.error)} onRetry={() => void orgQ.refetch()} />;
  if (!orgQ.data) return null;
  const canManage = hasPermission('org:manage');

  return (
    <form
      className="card space-y-4"
      onSubmit={(e) => {
        e.preventDefault();
        if (retention) updateMutation.mutate(Number(retention));
      }}
    >
      <h2 className="text-base font-semibold">
        <bdi>{orgQ.data.name}</bdi> <span className="text-muted font-normal">({orgQ.data.slug})</span>
      </h2>
      <Field label={t('settings.retention')} hint={t('settings.retentionHint')}>
        {(f) => (
          <input
            {...f}
            type="number"
            min={30}
            required
            readOnly={!canManage}
            className="input-field max-w-[11rem]"
            value={retention ?? String(orgQ.data.data_retention_days)}
            onChange={(e) => setRetention(e.target.value)}
          />
        )}
      </Field>
      {canManage && (
        <button type="submit" className="btn-primary" disabled={!retention || updateMutation.isPending}>
          {t('settings.save')}
        </button>
      )}
      {updateMutation.error && <ErrorAlert message={errorText(updateMutation.error)} />}
      <SuccessMessage>{updateMutation.isSuccess && retention === null && t('settings.saved')}</SuccessMessage>
    </form>
  );
};

const InvitationsCard: React.FC<{ actorRole: string }> = ({ actorRole }) => {
  const qc = useQueryClient();
  const { t, date, errorText } = useI18n();
  const roleName = useRoleName();
  const [email, setEmail] = useState('');
  const [role, setRole] = useState('recruiter');
  const [copied, setCopied] = useState(false);

  const invitationsQ = useQuery({
    queryKey: ['invitations'],
    queryFn: () => apiRequest<Invitation[]>('/organizations/invitations'),
  });
  const refresh = () => void qc.invalidateQueries({ queryKey: ['invitations'] });
  const inviteMutation = useMutation({
    mutationFn: () =>
      apiRequest<CreatedInvitation>('/organizations/invitations', {
        method: 'POST',
        body: JSON.stringify({ email, role }),
      }),
    onSuccess: () => {
      setEmail('');
      setCopied(false);
      refresh();
    },
  });
  const revokeMutation = useMutation({
    mutationFn: (id: string) => apiRequest(`/organizations/invitations/${id}`, { method: 'DELETE' }),
    onSuccess: refresh,
  });

  const created = inviteMutation.data;
  // The API returns the token only outside staging and production
  const link = created?.invitation_token
    ? `${window.location.origin}/invite#token=${encodeURIComponent(created.invitation_token)}`
    : null;
  const pending = invitationsQ.data?.filter((i) => i.status === 'pending') ?? [];

  return (
    <section className="card space-y-4">
      <h2 className="text-base font-semibold">{t('settings.invite')}</h2>
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          inviteMutation.mutate();
        }}
      >
        <Field label={t('settings.inviteEmail')} className="min-w-[14rem] flex-1">
          {(f) => (
            <input {...f} type="email" dir="ltr" required className="input-field" value={email} onChange={(e) => setEmail(e.target.value)} />
          )}
        </Field>
        <Field label={t('settings.inviteRole')} className="w-44">
          {(f) => (
            <select {...f} className="input-field" value={role} onChange={(e) => setRole(e.target.value)}>
              {rolesBelow(actorRole).map((r) => (
                <option key={r} value={r}>
                  {roleName(r)}
                </option>
              ))}
            </select>
          )}
        </Field>
        <button type="submit" className="btn-primary" disabled={inviteMutation.isPending}>
          {t('settings.inviteSend')}
        </button>
      </form>

      {inviteMutation.error && <ErrorAlert message={errorText(inviteMutation.error)} />}
      <SuccessMessage>
        {created?.email_delivered && t('settings.inviteSent', { email: created.invited_email })}
      </SuccessMessage>
      {created && !created.email_delivered && (
        <div role="status">
          <Notice tone="warning">
            <p>{t('settings.inviteNoEmail', { email: created.invited_email })}</p>
            {link && (
              <>
                <p className="mt-2">{t('settings.inviteLink')}</p>
                <div className="mt-1 flex flex-wrap items-center gap-2">
                  <code dir="ltr" className="break-all">
                    {link}
                  </code>
                  <button
                    type="button"
                    className="btn-secondary px-2 py-1 text-xs"
                    onClick={() => void navigator.clipboard.writeText(link).then(() => setCopied(true))}
                  >
                    {t(copied ? 'common.copied' : 'common.copy')}
                  </button>
                </div>
              </>
            )}
          </Notice>
        </div>
      )}

      <h3 className="text-sm font-semibold">{t('settings.pending')}</h3>
      {invitationsQ.error && (
        <ErrorAlert message={errorText(invitationsQ.error)} onRetry={() => void invitationsQ.refetch()} />
      )}
      {revokeMutation.error && <ErrorAlert message={errorText(revokeMutation.error)} />}
      {invitationsQ.data && pending.length === 0 && (
        <p className="text-muted text-sm">{t('settings.noPending')}</p>
      )}
      <ul className="divide-y divide-slate-200 text-sm dark:divide-slate-800">
        {pending.map((inv) => (
          <li key={inv.id} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
            <div>
              <div className="font-medium">{inv.invited_email}</div>
              <div className="text-muted text-xs">
                {roleName(inv.role)} · {t('settings.expires', { date: date(inv.expires_at) })}
              </div>
            </div>
            <button
              type="button"
              className="btn-secondary py-1 text-xs"
              aria-label={t('settings.revokeLabel', { email: inv.invited_email })}
              disabled={revokeMutation.isPending}
              onClick={() => revokeMutation.mutate(inv.id)}
            >
              {t('settings.revoke')}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
};

const MembersCard: React.FC = () => {
  const qc = useQueryClient();
  const { user, hasPermission, reload } = useAuth();
  const { t, errorText } = useI18n();
  const roleName = useRoleName();
  const [confirm, setConfirm] = useState<{ kind: 'remove' | 'transfer'; member: Member } | null>(null);

  const membersQ = useQuery({
    queryKey: ['members'],
    queryFn: () => apiRequest<Member[]>('/organizations/members'),
  });
  const refresh = () => void qc.invalidateQueries({ queryKey: ['members'] });
  const roleMutation = useMutation({
    mutationFn: ({ id, role }: { id: string; role: string }) =>
      apiRequest(`/organizations/members/${id}/role`, { method: 'PATCH', body: JSON.stringify({ role }) }),
    onSettled: refresh,
  });
  const confirmMutation = useMutation({
    mutationFn: ({ kind, member }: { kind: 'remove' | 'transfer'; member: Member }) =>
      kind === 'remove'
        ? apiRequest(`/organizations/members/${member.id}`, { method: 'DELETE' })
        : apiRequest('/organizations/ownership/transfer', {
            method: 'POST',
            body: JSON.stringify({ target_user_id: member.user_id }),
          }),
    onSuccess: async (_res, { kind }) => {
      setConfirm(null);
      refresh();
      if (kind === 'transfer') await reload(); // The current user's own role changed
    },
  });

  const ownRole = user?.role ?? '';
  const canManage = (m: Member) =>
    hasPermission('members:manage') && m.user_id !== user?.user_id && rolesBelow(ownRole).includes(m.role);
  const ask = (kind: 'remove' | 'transfer', member: Member) => {
    confirmMutation.reset();
    setConfirm({ kind, member });
  };

  return (
    <section className="card space-y-4">
      <h2 className="text-base font-semibold">{t('settings.members', { count: membersQ.data?.length ?? 0 })}</h2>
      {membersQ.isLoading && <LoadingSkeleton rows={2} />}
      {membersQ.error && <ErrorAlert message={errorText(membersQ.error)} onRetry={() => void membersQ.refetch()} />}
      {roleMutation.error && <ErrorAlert message={errorText(roleMutation.error)} />}
      <ul className="divide-y divide-slate-200 text-sm dark:divide-slate-800">
        {membersQ.data?.map((m) => (
          <li key={m.id} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
            <div>
              <div className="font-medium">
                <bdi>{m.full_name}</bdi>{' '}
                {m.user_id === user?.user_id && <span className="text-muted">{t('settings.you')}</span>}
              </div>
              <div className="text-muted text-xs">{m.email}</div>
            </div>
            {canManage(m) ? (
              <div className="flex flex-wrap items-center gap-2">
                <select
                  className="input-field w-40 py-1 text-xs"
                  aria-label={t('settings.changeRole', { name: m.full_name })}
                  value={m.role}
                  disabled={roleMutation.isPending}
                  onChange={(e) => roleMutation.mutate({ id: m.id, role: e.target.value })}
                >
                  {rolesBelow(ownRole).map((r) => (
                    <option key={r} value={r}>
                      {roleName(r)}
                    </option>
                  ))}
                </select>
                {ownRole === 'owner' && (
                  <button
                    type="button"
                    className="btn-secondary py-1 text-xs"
                    aria-label={t('settings.transferLabel', { name: m.full_name })}
                    onClick={() => ask('transfer', m)}
                  >
                    {t('settings.transfer')}
                  </button>
                )}
                <button
                  type="button"
                  className="btn-secondary py-1 text-xs text-rose-700 dark:text-rose-300"
                  aria-label={t('settings.removeLabel', { name: m.full_name })}
                  onClick={() => ask('remove', m)}
                >
                  {t('settings.remove')}
                </button>
              </div>
            ) : (
              <span className="badge bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-200">
                {roleName(m.role)}
              </span>
            )}
          </li>
        ))}
      </ul>

      {confirm && (
        <ConfirmDialog
          title={t(confirm.kind === 'remove' ? 'settings.removeTitle' : 'settings.transferTitle', {
            name: confirm.member.full_name,
          })}
          body={t(confirm.kind === 'remove' ? 'settings.removeBody' : 'settings.transferBody')}
          confirmLabel={t(confirm.kind === 'remove' ? 'settings.remove' : 'settings.transfer')}
          pending={confirmMutation.isPending}
          error={confirmMutation.error}
          onConfirm={() => confirmMutation.mutate(confirm)}
          onClose={() => setConfirm(null)}
        />
      )}
    </section>
  );
};

const AuditCard: React.FC = () => {
  const { t, date, errorText } = useI18n();
  const auditQ = useQuery({
    queryKey: ['audit'],
    queryFn: () => apiRequest<AuditItem[]>('/organizations/audit-events?limit=25'),
  });
  return (
    <section className="card space-y-3">
      <h2 className="text-base font-semibold">{t('settings.audit')}</h2>
      {auditQ.isLoading && <LoadingSkeleton rows={3} />}
      {auditQ.error && <ErrorAlert message={errorText(auditQ.error)} onRetry={() => void auditQ.refetch()} />}
      <ul className="divide-y divide-slate-200 text-xs dark:divide-slate-800">
        {auditQ.data?.map((a) => (
          <li key={a.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
            <bdi className="font-mono font-medium">{a.action}</bdi>
            <span className="text-muted">
              <bdi>{a.resource_type}</bdi> · {date(a.created_at)}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
};

export const SettingsPage: React.FC = () => {
  const { user, hasPermission } = useAuth();
  const { t } = useI18n();
  return (
    <div className="space-y-6">
      <PageHeader title={t('settings.title')} subtitle={t('settings.subtitle')} />
      <RetentionCard />
      <MembersCard />
      {hasPermission('members:manage') && user && <InvitationsCard actorRole={user.role} />}
      {hasPermission('audit:read') && <AuditCard />}
    </div>
  );
};
