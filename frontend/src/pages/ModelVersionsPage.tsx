import React from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import type { RegisteredModel } from '../types/api';
import { useAuth } from '../context/AuthContext';
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const ModelVersionsPage: React.FC = () => {
  const qc = useQueryClient();
  const { hasPermission } = useAuth();
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['ml-models'],
    queryFn: () => apiRequest<{ items: RegisteredModel[]; total: number }>('/ml/models'),
  });

  const promoteMutation = useMutation({
    mutationFn: (payload: { model_name: string; version: string }) =>
      apiRequest('/ml/models/promote', { method: 'POST', body: JSON.stringify(payload) }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['ml-models'] }),
  });

  if (isLoading) return <LoadingSkeleton rows={4} />;
  if (error) return <ErrorAlert message={(error as Error).message} onRetry={() => void refetch()} />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Model Registry & Versions</h1>
        <p className="text-sm text-slate-500">
          Immutable SHA-256 verified PyTorch artifacts with explicit dataset lineage and stage promotion.
        </p>
      </div>

      {promoteMutation.error && <ErrorAlert message={(promoteMutation.error as Error).message} />}

      {!data || data.items.length === 0 ? (
        <EmptyState
          title="No registered models found"
          description="Train models via `python -m ml.training.train --config configs/matching.yaml`."
        />
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {data.items.map((m) => (
            <div key={`${m.model_name}-${m.version}`} className="card space-y-3">
              <div className="flex items-start justify-between">
                <div>
                  <h2 className="text-base font-bold">
                    {m.model_name} <span className="font-mono text-brand-600">{m.version}</span>
                  </h2>
                  <p className="text-xs text-slate-500">
                    Dataset: {m.dataset_version} ({m.data_origin}) · Git: {m.git_revision} · Seed: {m.seed}
                  </p>
                </div>
                <span
                  className={`badge ${
                    m.stage === 'production'
                      ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-200'
                      : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  {m.stage}
                </span>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                SHA-256: {m.artifact_checksum_sha256.slice(0, 32)}…
              </div>
              <pre className="max-h-36 overflow-auto rounded-lg bg-slate-950 p-2.5 text-[11px] text-slate-200">
                {JSON.stringify(m.metrics, null, 2)}
              </pre>
              {m.stage !== 'production' && hasPermission('ml:manage') && (
                <button
                  className="btn-primary text-xs"
                  onClick={() => promoteMutation.mutate({ model_name: m.model_name, version: m.version })}
                >
                  Promote to Production
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
