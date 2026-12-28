"""Prometheus metrics and optional OpenTelemetry instrumentation.

Never attach candidate PII (names, emails, raw text) to metric labels or spans.
"""

from __future__ import annotations

import os
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_client.multiprocess import MultiProcessCollector
from prometheus_client.registry import Collector

from backend.app.core.logging import get_logger

logger = get_logger(__name__)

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
ML_DATA_QUALITY_FAILURES_TOTAL = Counter(
    "tip_ml_data_quality_failures_total",
    "Data quality validation failures",
    ["stage"],
)


def render_prometheus_metrics(infrastructure: Collector | None = None) -> tuple[bytes, str]:
    """Render process metrics plus, once per scrape, shared infrastructure gauges.

    With several uvicorn workers each process has its own registry and a scrape would hit a
    random one, so PROMETHEUS_MULTIPROC_DIR must be set and the workers' values are merged.
    """
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        merged = CollectorRegistry()
        MultiProcessCollector(merged)  # type: ignore[no-untyped-call]
        payload = generate_latest(merged)
    else:
        payload = generate_latest()
    if infrastructure is not None:
        shared = CollectorRegistry()
        shared.register(infrastructure)
        payload += generate_latest(shared)
    return payload, CONTENT_TYPE_LATEST


def setup_opentelemetry(app: Any, enabled: bool, service_name: str, endpoint: str) -> None:
    """Optionally attach OpenTelemetry FastAPI instrumentation."""
    if not enabled:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app)
    except Exception:
        # Telemetry must never take down the application, but its absence must be visible
        logger.exception("OpenTelemetry initialization failed; tracing is disabled")
