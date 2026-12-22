"""Alembic entry point: `uv run alembic upgrade head` (from api/).

We use Alembic only to apply versioned SQL files in order and remember which
ones ran (table `alembic_version`). There are no ORM models: the app talks to
Postgres with psycopg and plain SQL (ADR-0004).

The URL comes from DATABASE_URL (api/.env locally, Render env var in prod),
never from alembic.ini, so no password lives in a committed file.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from supportops_api.settings import Settings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def _url() -> str:
    settings = Settings()
    if settings.database_url is None:
        raise RuntimeError("DATABASE_URL is not set")
    url = settings.database_url.get_secret_value()
    # SQLAlchemy needs the driver in the scheme: postgresql+psycopg = psycopg 3.
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it (review)."""
    context.configure(url=_url(), literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    # NullPool: a one-off command needs one connection, not a pool.
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        # transaction_per_migration: each file commits on its own, so a failure
        # in file 3 leaves files 1-2 applied and recorded (Postgres DDL is
        # transactional, so file 3 rolls back completely).
        context.configure(connection=connection, transaction_per_migration=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
