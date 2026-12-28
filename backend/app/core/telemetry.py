"""Prometheus metrics and optional OpenTelemetry instrumentation.

Never attach candidate PII (names, emails, raw text) to metric labels or spans.
"""

from __future__ import annotations

import time
from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

# Application metrics
HTTP_REQUESTS_TOTAL = Counter(
    "tip_http_requests_total",
    "Total HTTP requests handled",
    ["method", "path", "status_code"],
)
HTTP_REQUEST_LATENCY_SECONDS = Histogram(
    "tip_http_request_latency_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
DB_QUERY_LATENCY_SECONDS = Histogram(
    "tip_db_query_latency_seconds",
    "Database operation latency in seconds",
    ["operation"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
REDIS_LATENCY_SECONDS = Histogram(
    "tip_redis_latency_seconds",
    "Redis operation latency in seconds",
    ["operation"],
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1),
)
CELERY_QUEUE_DEPTH = Gauge(
    "tip_celery_queue_depth",
    "Approximate queued background tasks",
    ["queue"],
)

# ML Inference & Monitoring metrics
ML_INFERENCE_REQUESTS_TOTAL = Counter(
    "tip_ml_inference_requests_total",
    "Total ML inference invocations",
    ["model_name", "model_version", "status"],
)
ML_INFERENCE_LATENCY_SECONDS = Histogram(
    "tip_ml_inference_latency_seconds",
    "ML model inference latency in seconds",
    ["model_name", "model_version"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
ML_INFERENCE_BATCH_SIZE = Histogram(
    "tip_ml_inference_batch_size",
    "Batch size of ML inference calls",
    ["model_name"],
    buckets=(1, 2, 4, 8, 16, 32, 64),
)
ML_PREDICTION_SCORE = Histogram(
    "tip_ml_prediction_score",
    "Distribution of predicted match/confidence scores",
    ["model_name", "model_version"],
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
ML_DRIFT_SCORE = Gauge(
    "tip_ml_drift_score",
    "Latest computed drift score (PSI / cosine distance / KS stat)",
    ["model_name", "metric_type"],
)
ML_DATA_QUALITY_FAILURES_TOTAL = Counter(
    "tip_ml_data_quality_failures_total",
    "Data quality validation failures",
    ["stage"],
)
ML_GPU_MEMORY_USED_BYTES = Gauge(
    "tip_ml_gpu_memory_used_bytes",
    "Allocated GPU memory in bytes (0 when running on CPU)",
)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Export current Prometheus registry text format."""
    return generate_latest(), CONTENT_TYPE_LATEST


def setup_opentelemetry(app: Any, enabled: bool, service_name: str, endpoint: str) -> None:
    """Optionally attach OpenTelemetry FastAPI instrumentation."""
    if not enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
        except Exception:
            exporter = ConsoleSpanExporter()
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app)
    except Exception:
        # Telemetry initialization must never take down the application
        pass


class LatencyTimer:
    """Context manager recording elapsed wall-clock seconds."""

    def __init__(self) -> None:
        self.start = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> LatencyTimer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        self.elapsed = time.perf_counter() - self.start
