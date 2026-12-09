"""Tests for 1,000+ persistent runs, Redis caching, and pagination."""

from __future__ import annotations

import pytest

from agentbench.api.deps import AppContainer
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import AgentConfig


@pytest.mark.asyncio
async def test_1100_persistent_runs_and_redis_cache(container: AppContainer) -> None:
    # 220 tasks x 5 seeds = 1,100 runs in one persistent experiment
    tasks = container.task_registry.all()
    assert len(tasks) == 220
    seeds = [101, 102, 103, 104, 105]

    cfg = AgentConfig(
        provider="google",
        model="gemini/gemini-2.0-flash",
        model_version="2.0-flash-001",
        enable_judge=False,  # Fast deterministic batch scoring across 1,100 runs
    )
    summary = await container.runner.run_experiment(
        name="scale-test-1100-runs",
        description="Verify 1,000+ persistent runs across all 220 tasks x 5 seeds",
        agent_config=cfg,
        tasks=tasks,
        seeds=seeds,
        persist_traces=False,
    )

    assert summary.total_runs == 1100
    assert summary.completed_runs == 1100
    assert summary.failed_runs == 0
    assert 0.0 < summary.pass_rate <= 1.0

    # Verify paginated queries over 1,100 persisted runs
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        page1, total = await repo.list_runs(
            experiment_id=summary.experiment_id, offset=0, limit=500
        )
        page2, _ = await repo.list_runs(
            experiment_id=summary.experiment_id, offset=500, limit=500
        )
        page3, _ = await repo.list_runs(
            experiment_id=summary.experiment_id, offset=1000, limit=500
        )

    assert total == 1100
    assert len(page1) == 500
    assert len(page2) == 500
    assert len(page3) == 100

    # Verify Redis cache hit on identical config + subset of tasks
    cached_summary = await container.runner.run_experiment(
        name="cache-hit-check",
        description="Verify cached replay",
        agent_config=cfg,
        tasks=tasks[:20],
        seeds=[101],
        use_cache=True,
        persist_traces=False,
    )
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        cached_runs, _ = await repo.list_runs(
            experiment_id=cached_summary.experiment_id, limit=50
        )
    assert len(cached_runs) == 20
    assert all(r.cached is True for r in cached_runs)
