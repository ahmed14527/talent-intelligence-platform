"""Alembic migration environment."""

from __future__ import annotations

import os
import time
from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection, engine_from_config, pool, text

from backend.app.database.base import Base
from backend.app.models import *  # noqa: F401, F403 — ensure metadata includes all tables

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Allow DATABASE_URL env var to override alembic.ini
env_db_url = os.getenv("DATABASE_URL")
if env_db_url:
    # ConfigParser treats % as interpolation; URL-encoded passwords contain it
    config.set_main_option("sqlalchemy.url", env_db_url.replace("%", "%%"))

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


# Arbitrary application-wide key identifying "schema migration in progress"
_MIGRATION_LOCK_KEY = 7215034401
_MIGRATION_LOCK_TIMEOUT_SECONDS = 300


def _acquire_migration_lock(connection: Connection) -> None:
    """Serialize replicas that start (and migrate) at the same time.

    Polls instead of blocking in pg_advisory_lock(): a blocked waiter holds a snapshot that
    CREATE INDEX CONCURRENTLY in the winner would wait for, deadlocking both. The session-level
    lock is released when the connection closes.
    """
    if connection.dialect.name != "postgresql":
        return
    deadline = time.monotonic() + _MIGRATION_LOCK_TIMEOUT_SECONDS
    while True:
        acquired = connection.scalar(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": _MIGRATION_LOCK_KEY}
        )
        connection.commit()
        if acquired:
            return
        if time.monotonic() > deadline:
            raise RuntimeError("Timed out waiting for another migration to finish.")
        time.sleep(1.0)


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        _acquire_migration_lock(connection)
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
