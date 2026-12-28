"""SQLAlchemy engine and session management with transaction boundaries."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import Settings, get_settings


def build_engine(settings: Settings | None = None, database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy 2.x Engine."""
    cfg = settings or get_settings()
    url = database_url or cfg.database_url
    connect_args: dict[str, Any] = {}
    engine_kwargs: dict[str, Any] = {
        "echo": cfg.db_echo,
        "pool_pre_ping": True,
        "future": True,
    }
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        engine_kwargs["connect_args"] = connect_args
    else:
        engine_kwargs["pool_size"] = cfg.db_pool_size
        engine_kwargs["max_overflow"] = cfg.db_max_overflow
        engine_kwargs["pool_timeout"] = cfg.db_pool_timeout_seconds
        engine_kwargs["pool_recycle"] = cfg.db_pool_recycle_seconds
        if url.startswith("postgresql") and cfg.db_statement_timeout_ms > 0:
            connect_args["options"] = f"-c statement_timeout={cfg.db_statement_timeout_ms}"
        connect_args["connect_timeout"] = 5
        engine_kwargs["connect_args"] = connect_args

    engine = create_engine(url, **engine_kwargs)

    if url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def init_db_engine(database_url: str | None = None, settings: Settings | None = None) -> Engine:
    """Initialize global engine and session factory (safe for tests and app startup)."""
    global _engine, _session_factory
    _engine = build_engine(settings=settings, database_url=database_url)
    _session_factory = sessionmaker(
        bind=_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        class_=Session,
    )
    return _engine


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        return init_db_engine()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        init_db_engine()
    assert _session_factory is not None
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped DB session with safe rollback on error."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_health() -> bool:
    """Verify live database connectivity."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
