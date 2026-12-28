import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { apiRequest } from '../api/client';
import type { RegisteredModel } from '../types/api';
import { EmptyState, ErrorAlert, LoadingSkeleton } from '../components/StateViews';

export const ExperimentsPage: React.FC = () => {
  const { data, isLoading, error } = useQuery({
    queryKey: ['ml-experiments'],
    queryFn: () => apiRequest<{ items: RegisteredModel[]; total: number }>('/ml/experiments'),
  });

  if (isLoading) return <LoadingSkeleton rows={5} />;
  if (error) return <ErrorAlert message={(error as Error).message} />;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Training Experiments (MLflow Tracked)</h1>
        <p className="text-sm text-slate-500">
          Epoch-by-epoch training losses, validation curves, and reproducible manifests.
        </p>
      </div>

      {!data || data.items.length === 0 ? (
        <EmptyState title="No experiments recorded" description="Run the PyTorch training pipeline to log experiments." />
      ) : (
        <div className="space-y-6">
          {data.items.map((exp) => (
            <div key={`${exp.model_name}-${exp.version}`} className="card space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-bold">
                    {exp.model_name}:{exp.version}
                  </h2>
                  <p className="text-xs text-slate-500">
                    MLflow Run: {exp.mlflow_run_id || 'local'} · Origin: {exp.data_origin} · Seed: {exp.seed}
                  </p>
                </div>
                <span className="badge bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-200">
                  {exp.data_origin}
                </span>
              </div>
              {exp.training_history && exp.training_history.length > 0 && (
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={exp.training_history}>
                      <CartesianGrid strokeDasharray="3 3" opacity={0.2} />
                      <XAxis dataKey="epoch" />
                      <YAxis />
                      <Tooltip />
                      <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4f46e5" strokeWidth={2} />
                      {exp.training_history[0].val_roc_auc !== undefined && (
                        <Line type="monotone" dataKey="val_roc_auc" name="Val ROC-AUC" stroke="#10b981" strokeWidth={2} />
                      )}
                      {exp.training_history[0].val_ndcg_at_5 !== undefined && (
                        <Line type="monotone" dataKey="val_ndcg_at_5" name="Val NDCG@5" stroke="#10b981" strokeWidth={2} />
                      )}
                      {exp.training_history[0].val_micro_f1 !== undefined && (
                        <Line type="monotone" dataKey="val_micro_f1" name="Val Micro-F1" stroke="#10b981" strokeWidth={2} />
                      )}
                      {exp.training_history[0].val_mean_ap !== undefined && (
                        <Line type="monotone" dataKey="val_mean_ap" name="Val mAP" stroke="#10b981" strokeWidth={2} />
                      )}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
