"""Async database engine and session lifecycle management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from agentbench.db.models import Base


class DatabaseManager:
    """Manages SQLAlchemy async engine and session creation for PostgreSQL or SQLite."""

    def __init__(self, database_url: str, echo: bool = False) -> None:
        self.database_url = database_url
        engine_kwargs: dict = {"echo": echo, "future": True}
        if database_url.startswith("postgresql"):
            engine_kwargs.update(
                pool_size=20,
                max_overflow=30,
                pool_pre_ping=True,
            )
        self.engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)
        self.session_factory = async_sessionmaker(
            bind=self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    async def init_db(self) -> None:
        """Create schema tables if they do not exist."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def drop_db(self) -> None:
        """Drop all tables (used in test teardown)."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)

    async def close(self) -> None:
        await self.engine.dispose()

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
