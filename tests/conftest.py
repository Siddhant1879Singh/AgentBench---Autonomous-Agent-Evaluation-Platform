"""Pytest fixtures for AgentBench unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from agentbench.api.deps import AppContainer, build_container
from agentbench.config import Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    db_path = tmp_path / "test_agentbench.db"
    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_path.as_posix()}",
        redis_url="redis://localhost:6399/0",  # Triggers in-memory fallback cleanly
        offline_simulation=True,
        default_concurrency=32,
        execution_timeout_seconds=5,
    )


@pytest_asyncio.fixture
async def container(test_settings: Settings) -> AppContainer:
    c = build_container(test_settings)
    await c.db.init_db()
    await c.redis.connect()
    try:
        yield c
    finally:
        await c.redis.close()
        await c.db.close()
