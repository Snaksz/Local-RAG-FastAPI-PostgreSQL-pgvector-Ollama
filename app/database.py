"""SQLAlchemy engine/session setup.

We use a synchronous engine (psycopg 3 driver) on purpose: FastAPI runs
sync `def` route handlers in a threadpool automatically, so there is no
need for the added complexity of an async driver here. This keeps the
pgvector integration and Alembic setup simple and predictable.
"""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True, future=True)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, future=True)


class Base(DeclarativeBase):
    """Base class for all ORM models."""


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
