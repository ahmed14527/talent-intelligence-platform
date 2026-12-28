"""FastAPI application factory with security headers, rate limiting, metrics, and graceful lifecycle."""

from __future__ import annotations

import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import anyio
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DataError, IntegrityError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from backend.app.api.v1.router import api_v1_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import AppError, AuthenticationError
from backend.app.core.logging import configure_logging, get_logger, request_id_ctx, tenant_id_ctx
from backend.app.core.middleware import RequestBodyLimitMiddleware
from backend.app.core.rate_limit import (
    DistributedRateLimiter,
    build_privacy_safe_rate_key,
    extract_route_category,
    parse_trusted_networks,
    resolve_client_ip,
)
from backend.app.core.runtime_metrics import InfrastructureCollector
from backend.app.core.security import decode_access_token
from backend.app.core.telemetry import (
    HTTP_REQUEST_LATENCY_SECONDS,
    HTTP_REQUESTS_TOTAL,
    render_prometheus_metrics,
    setup_opentelemetry,
)
from backend.app.database.base import Base
from backend.app.database.session import check_database_health, init_db_engine
from ml.inference.client import RemoteInferenceClient
from ml.inference.engine import InferenceEngine

logger = get_logger(__name__)
access_logger = get_logger("tip.access")

_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_PROBE_PATHS = frozenset({"/health", "/ready", "/metrics"})


def _error_response(status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details or {}}},
    )


def create_app(
    settings: Settings | None = None,
    *,
    inference_engine: Any = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level, cfg.log_format)
    for warning in cfg.deployment_warnings():
        logger.warning("Deployment configuration warning: %s", warning)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = init_db_engine(cfg.database_url, settings=cfg)
        # Ensure schema exists in dev/test when starting directly without external migration runner
        if cfg.app_env in ("development", "test"):
            Base.metadata.create_all(bind=engine)

        if inference_engine is not None:
            app.state.inference_engine = inference_engine
        elif cfg.inference_mode == "remote":
            # F-10: Strict remote inference routing — NEVER silently fall back to local weights
            remote_client = RemoteInferenceClient(
                base_url=cfg.inference_service_url,
                service_secret=cfg.inference_service_secret,
                registry_dir=cfg.model_registry_dir,
                timeout_seconds=cfg.inference_timeout_seconds,
                token_ttl_seconds=cfg.inference_service_token_ttl_seconds,
            )
            statuses = remote_client.load_all_available()
            logger.info("Remote inference client initialized", extra={"extra_data": {"status": statuses}})
            app.state.inference_engine = remote_client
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
            logger.info("Local inference engine initialized", extra={"extra_data": {"models": statuses}})
            app.state.inference_engine = ml_engine

        yield

        eng = getattr(app.state, "inference_engine", None)
        if eng is not None and inference_engine is None:
            eng.shutdown()
        rl: DistributedRateLimiter | None = getattr(app.state, "rate_limiter", None)
        if rl is not None:
            rl.close()
        logger.info("Application shutdown complete")

    # STG-SEC-01: Disable interactive Swagger/ReDoc and OpenAPI schema in production
    is_prod = cfg.app_env == "production"
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )

    if settings is not None:
        # Routes resolve Depends(get_settings): without this they would silently use the global
        # environment settings (different secret, upload directory, ...) than the app itself.
        app.dependency_overrides[get_settings] = lambda: cfg

    trusted_networks = parse_trusted_networks(cfg.trusted_proxies_list)
    rate_limiter = DistributedRateLimiter(
        backend=cfg.rate_limit_backend,
        redis_url=cfg.redis_url,
        max_requests=cfg.rate_limit_requests_per_minute,
        auth_max_requests=cfg.rate_limit_auth_per_minute,
        window_seconds=60,
        socket_timeout_seconds=cfg.redis_socket_timeout_seconds,
        fail_closed_on_sensitive=cfg.rate_limit_fail_closed_in_prod
        and cfg.app_env in ("staging", "production"),
        app_env=cfg.app_env,
        login_per_account=cfg.rate_limit_login_per_account,
        login_window_seconds=cfg.rate_limit_login_window_seconds,
    )
    app.state.rate_limiter = rate_limiter
    app.state.trusted_networks = trusted_networks
    # Dedicated slots: limiter checks must not queue behind slow handlers in the shared threadpool
    limiter_slots = anyio.CapacityLimiter(16)

    # Middleware added later wraps middleware added earlier, so this one is innermost
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_json_bytes=cfg.max_json_body_bytes,
        max_upload_bytes=cfg.max_upload_size_bytes,
    )

    def _verified_actor(request: Request) -> str | None:
        """Identity from a *verified* access token.

        The raw header must never influence the key: any made-up `Bearer x` would otherwise get
        a fresh bucket and disable rate limiting entirely.
        """
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            return None
        try:
            claims = decode_access_token(token.strip(), cfg)
        except AuthenticationError:
            return None
        return f"{claims['sub']}:{claims['org_id']}"

    def _check_rate_limit(request: Request) -> None:
        category = extract_route_category(request.url.path, cfg.api_v1_prefix)
        actor = _verified_actor(request)
        key = build_privacy_safe_rate_key(
            client_ip="user" if actor else resolve_client_ip(request, trusted_networks),
            route_category=category,
            actor_identity=actor,
        )
        rate_limiter.check(key, route_category=category)

    def _apply_security_headers(resp: Response, req_id: str, path: str) -> None:
        resp.headers["X-Request-ID"] = req_id
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        # Allow Swagger/ReDoc assets in non-production docs routes; enforce strict CSP on all API routes
        if is_prod or path not in ("/docs", "/redoc"):
            resp.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
        resp.headers["Cache-Control"] = "no-store"
        if cfg.enable_hsts:
            resp.headers["Strict-Transport-Security"] = f"max-age={cfg.hsts_max_age_seconds}"

    @app.middleware("http")
    async def observability_and_security_middleware(request: Request, call_next: Any) -> Response:
        supplied_id = request.headers.get("X-Request-ID", "")
        req_id = supplied_id if _REQUEST_ID_RE.fullmatch(supplied_id) else str(uuid.uuid4())
        tok_req = request_id_ctx.set(req_id)
        tok_ten = tenant_id_ctx.set(None)
        path = request.url.path
        t0 = time.perf_counter()
        response: Response
        try:
            try:
                if path.startswith(cfg.api_v1_prefix) and request.method != "OPTIONS":
                    await anyio.to_thread.run_sync(
                        _check_rate_limit, request, limiter=limiter_slots
                    )
                response = await call_next(request)
            except AppError as exc:
                response = _error_response(exc.status_code, exc.code, exc.message, exc.details)
            except Exception:
                # Convert here (not in ServerErrorMiddleware) so unhandled failures still get
                # security headers, a correlation ID, and are counted as 5xx by the alerts.
                logger.exception("Unhandled application error")
                response = _error_response(
                    500, "internal_error", "An unexpected error occurred.", {"request_id": req_id}
                )

            elapsed = time.perf_counter() - t0
            _apply_security_headers(response, req_id, path)

            route = request.scope.get("route")
            # Never label by raw URL: scanners would create unbounded metric series
            template = getattr(route, "path", None) or "__unmatched__"
            method = request.method if request.method in _KNOWN_METHODS else "OTHER"
            if cfg.enable_metrics:
                HTTP_REQUESTS_TOTAL.labels(
                    method=method, path=template, status_code=str(response.status_code)
                ).inc()
                HTTP_REQUEST_LATENCY_SECONDS.labels(method=method, path=template).observe(elapsed)
            if path not in _PROBE_PATHS:
                tenant_id_ctx.set(getattr(request.state, "tenant_id", None))
                access_logger.info(
                    "request",
                    extra={
                        "extra_data": {
                            "method": method,
                            "route": template,
                            "status": response.status_code,
                            "duration_ms": round(elapsed * 1000, 2),
                        }
                    },
                )
            return response
        finally:
            request_id_ctx.reset(tok_req)
            tenant_id_ctx.reset(tok_ten)

    # Outermost, so error and 429 responses also carry CORS headers
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        return _error_response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Same shape as FastAPI's default, minus `input`/`ctx`, which echo passwords and tokens
        safe = [{k: e[k] for k in ("type", "loc", "msg") if k in e} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(safe)})

    @app.exception_handler(IntegrityError)
    async def integrity_error_handler(_request: Request, exc: IntegrityError) -> JSONResponse:
        logger.warning("Integrity constraint violated: %s", type(exc.orig).__name__)
        return _error_response(409, "conflict", "The request conflicts with existing data.")

    @app.exception_handler(DataError)
    async def data_error_handler(_request: Request, exc: DataError) -> JSONResponse:
        logger.warning("Database rejected a value: %s", type(exc.orig).__name__)
        return _error_response(422, "validation_error", "A field contains an unsupported value.")

    @app.exception_handler(OperationalError)
    @app.exception_handler(PoolTimeoutError)
    async def database_unavailable_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Database operation failed: %s", type(exc).__name__)
        return _error_response(
            503, "service_unavailable", "The database is temporarily unavailable. Please retry."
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
        redis_ok = rate_limiter.ping()
        # Unauthenticated endpoint: expose state only, never load errors, versions, or lineage
        public_ml = {k: ml_health[k] for k in ("ready", "status", "mode", "device") if k in ml_health}
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={
                "ready": is_ready,
                "database": "ok" if db_ok else "unavailable",
                "redis": "not_configured" if redis_ok is None else "ok" if redis_ok else "unavailable",
                "ml_inference": public_ml,
            },
        )

    if cfg.enable_metrics:
        infrastructure = InfrastructureCollector(cfg)

        @app.get("/metrics", tags=["Observability"], include_in_schema=False)
        def metrics() -> Response:
            payload, content_type = render_prometheus_metrics(infrastructure)
            return Response(content=payload, media_type=content_type)

    app.include_router(api_v1_router, prefix=cfg.api_v1_prefix)
    setup_opentelemetry(app, cfg.otel_enabled, cfg.otel_service_name, cfg.otel_exporter_otlp_endpoint)
    return app


app = create_app()
