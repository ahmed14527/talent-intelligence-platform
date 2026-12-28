import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { apiRequest } from '../api/client';
import { ErrorAlert, LoadingSkeleton } from '../components/StateViews';

interface MLMetricsData {
  total_inferences_logged: number;
  latency_ms: { p50: number; p95: number; p99: number };
  per_model_counts: Record<string, number>;
  drift_report: {
    overall_status: string;
    reference_size: number;
    current_size: number;
    note?: string;
    prediction_drift?: { psi: number; ks_statistic: number; wasserstein: number; status: string };
  } | null;
  recent_inferences: Array<{
    id: string;
    model_name: string;
    model_version: string;
    task_type: string;
    batch_size: number;
    latency_ms: number;
    device: string;
    status: string;
    mean_score: number | null;
    created_at: string;
  }>;
}

interface MLHealthData {
  status: string;
  ready: boolean;
  device: string;
  cuda_available: boolean;
  gpu_memory_allocated_bytes: number;
  embedding_cache: { size: number; max_items: number; hits: number; misses: number };
}

export const MonitoringPage: React.FC = () => {
  const metricsQ = useQuery({
    queryKey: ['ml-metrics'],
    queryFn: () => apiRequest<MLMetricsData>('/ml/metrics'),
  });
  const healthQ = useQuery({
    queryKey: ['ml-health'],
    queryFn: () => apiRequest<MLHealthData>('/ml/health'),
  });

  if (metricsQ.isLoading || healthQ.isLoading) return <LoadingSkeleton rows={6} />;
  if (metricsQ.error) return <ErrorAlert message={(metricsQ.error as Error).message} />;

  const m = metricsQ.data!;
  const h = healthQ.data;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">ML Model Monitoring & Drift Detection</h1>
        <p className="text-sm text-slate-500">
          Real PII-free inference telemetry, latency percentiles, cache utilization, and PSI/KS distribution drift.
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="card">
          <p className="text-xs uppercase text-slate-500">Logged Inferences</p>
          <p className="mt-1 text-2xl font-bold">{m.total_inferences_logged}</p>
        </div>
        <div className="card">
          <p className="text-xs uppercase text-slate-500">Latency P50 / P95 / P99</p>
          <p className="mt-1 text-lg font-bold">
            {m.latency_ms.p50} / {m.latency_ms.p95} / {m.latency_ms.p99} ms
          </p>
        </div>
        <div className="card">
          <p className="text-xs uppercase text-slate-500">Serving Device</p>
          <p className="mt-1 text-2xl font-bold uppercase">{h?.device || 'cpu'}</p>
          <p className="text-xs text-slate-500">
            Cache: {h?.embedding_cache.hits ?? 0} hits / {h?.embedding_cache.misses ?? 0} misses
          </p>
        </div>
        <div className="card">
          <p className="text-xs uppercase text-slate-500">Drift Status (Matching)</p>
          <p className="mt-1 text-xl font-bold uppercase">
            {m.drift_report?.overall_status || 'unknown'}
          </p>
          {m.drift_report?.prediction_drift && (
            <p className="text-xs text-slate-500">
              PSI: {m.drift_report.prediction_drift.psi} · KS: {m.drift_report.prediction_drift.ks_statistic}
            </p>
          )}
          {m.drift_report?.note && <p className="mt-1 text-[11px] text-slate-400">{m.drift_report.note}</p>}
        </div>
      </div>

      <div className="card overflow-x-auto">
        <h2 className="mb-3 text-base font-semibold">Recent Inference Telemetry (PII-Free)</h2>
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-200 uppercase text-slate-500 dark:border-slate-800">
            <tr>
              <th className="py-2 pr-4">Model</th>
              <th className="py-2 pr-4">Task</th>
              <th className="py-2 pr-4">Batch</th>
              <th className="py-2 pr-4">Latency (ms)</th>
              <th className="py-2 pr-4">Mean Score</th>
              <th className="py-2">Device</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
            {m.recent_inferences.map((row) => (
              <tr key={row.id}>
                <td className="py-2 pr-4 font-mono">
                  {row.model_name}:{row.model_version}
                </td>
                <td className="py-2 pr-4">{row.task_type}</td>
                <td className="py-2 pr-4">{row.batch_size}</td>
                <td className="py-2 pr-4">{row.latency_ms}</td>
                <td className="py-2 pr-4">{row.mean_score ?? '—'}</td>
                <td className="py-2 uppercase">{row.device}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
