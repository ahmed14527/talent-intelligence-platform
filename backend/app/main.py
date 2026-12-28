"""FastAPI application factory with security headers, rate limiting, metrics, and graceful lifecycle."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1.router import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import AppError
from backend.app.core.logging import configure_logging, get_logger, request_id_ctx, tenant_id_ctx
from backend.app.core.security import SlidingWindowRateLimiter
from backend.app.core.telemetry import (
    HTTP_REQUEST_LATENCY_SECONDS,
    HTTP_REQUESTS_TOTAL,
    render_prometheus_metrics,
    setup_opentelemetry,
)
from backend.app.database.base import Base
from backend.app.database.session import check_database_health, init_db_engine
from ml.inference.engine import InferenceEngine

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    inference_engine: InferenceEngine | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, cfg.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = init_db_engine(cfg.database_url)
        # Ensure schema exists in dev/test when starting directly without external migration runner
        if cfg.app_env in ("development", "test"):
            Base.metadata.create_all(bind=engine)

        if inference_engine is not None:
            app.state.inference_engine = inference_engine
        else:
            ml_engine = InferenceEngine(
                registry_dir=cfg.model_registry_dir,
                device=cfg.inference_device,
                max_batch_size=cfg.inference_max_batch_size,
                timeout_seconds=cfg.inference_timeout_seconds,
                cache_max_items=cfg.embedding_cache_max_items,
                cache_ttl_seconds=cfg.embedding_cache_ttl_seconds,
            )
            statuses = ml_engine.load_all_available()
            logger.info("Inference engine initialized", extra={"extra_data": {"models": statuses}})
            app.state.inference_engine = ml_engine

        yield

        eng: InferenceEngine | None = getattr(app.state, "inference_engine", None)
        if eng is not None and inference_engine is None:
            eng.shutdown()
        logger.info("Application shutdown complete")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests_per_minute, window_seconds=60
    )
    app.state.rate_limiter = rate_limiter

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
    )

    @app.middleware("http")
    async def observability_and_security_middleware(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        tok_req = request_id_ctx.set(req_id)
        tok_ten = tenant_id_ctx.set(None)
        t0 = time.perf_counter()

        # Apply sliding-window rate limiting on API routes (skip health/metrics)
        client_host = request.client.host if request.client else "unknown"
        if request.url.path.startswith(cfg.api_v1_prefix):
            try:
                rate_limiter.check(f"{client_host}:{request.url.path.split('/')[3] if len(request.url.path.split('/')) > 3 else 'api'}")
            except AppError as exc:
                request_id_ctx.reset(tok_req)
                tenant_id_ctx.reset(tok_ten)
                return JSONResponse(
                    status_code=exc.status_code,
                    content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}},
                    headers={"X-Request-ID": req_id},
                )

        try:
            response: Response = await call_next(request)
        finally:
            elapsed = time.perf_counter() - t0
            request_id_ctx.reset(tok_req)
            tenant_id_ctx.reset(tok_ten)

        # Security headers
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Cache-Control"] = "no-store"

        if cfg.enable_metrics:
            route = request.scope.get("route")
            path_template = route.path if route and hasattr(route, "path") else request.url.path
            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                path=path_template,
                status_code=str(response.status_code),
            ).inc()
            HTTP_REQUEST_LATENCY_SECONDS.labels(
                method=request.method,
                path=path_template,
            ).observe(elapsed)

        return response

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}},
        )

    @app.get("/health", tags=["Health"])
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": cfg.app_name, "version": cfg.app_version}

    @app.get("/ready", tags=["Health"])
    def ready(request: Request) -> JSONResponse:
        db_ok = check_database_health()
        ml_eng: InferenceEngine | None = getattr(request.app.state, "inference_engine", None)
        ml_health = ml_eng.health() if ml_eng else {"ready": False}
        is_ready = db_ok and bool(ml_health.get("ready", False))
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={
                "ready": is_ready,
                "database": "ok" if db_ok else "unavailable",
                "ml_inference": ml_health,
            },
        )

    if cfg.enable_metrics:

        @app.get("/metrics", tags=["Observability"], include_in_schema=False)
        def metrics() -> Response:
            payload, content_type = render_prometheus_metrics()
            return Response(content=payload, media_type=content_type)

    app.include_router(api_v1_router, prefix=cfg.api_v1_prefix)
    setup_opentelemetry(app, cfg.otel_enabled, cfg.otel_service_name, cfg.otel_exporter_otlp_endpoint)
    return app


app = create_app()
