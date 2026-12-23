"""Database engine, session management, initialization, and health checks."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.logging import get_logger
from app.infrastructure.database.base import Base

logger = get_logger(__name__)


def build_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine tuned for SQLite or PostgreSQL."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            # SQLite disables foreign-key cascade enforcement unless explicitly enabled.
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


class DatabaseManager:
    """Owns the SQLAlchemy engine and session factory for an app instance."""

    def __init__(self, settings: Settings) -> None:
        self.database_url = settings.database_url
        self.engine = build_engine(self.database_url)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            class_=Session,
        )

    def _ensure_sqlite_columns(self) -> None:
        """Apply safe additive column migrations for existing local SQLite DBs."""
        if self.engine.dialect.name != "sqlite":
            return
        with self.engine.begin() as connection:
            existing = {
                row[1]
                for row in connection.execute(text("PRAGMA table_info(messages)")).fetchall()
            }
            if existing and "safety_flagged" not in existing:
                connection.execute(
                    text("ALTER TABLE messages ADD COLUMN safety_flagged BOOLEAN NOT NULL DEFAULT 0")
                )
            if existing and "safety_reasons" not in existing:
                connection.execute(
                    text("ALTER TABLE messages ADD COLUMN safety_reasons JSON NOT NULL DEFAULT '[]'")
                )

    def init_db(self) -> None:
        """Create database tables for all registered ORM models."""
        # Ensure ORM model modules are imported before create_all().
        from app.infrastructure.database import models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)
        self._ensure_sqlite_columns()
        logger.info("Database schema initialized (%s)", self.engine.dialect.name)

    def check_connection(self) -> bool:
        """Execute a lightweight probe query to verify DB connectivity."""
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.error("Database health check failed: %s", exc)
            return False

    def session_scope(self) -> Generator[Session, None, None]:
        """Yield a SQLAlchemy session and ensure it closes cleanly."""
        session = self.session_factory()
        try:
            yield session
        finally:
            session.close()

    def dispose(self) -> None:
        """Dispose pooled database connections cleanly on shutdown."""
        self.engine.dispose()
