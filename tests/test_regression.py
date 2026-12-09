"""Tests for statistical regression detection across model versions & configs."""

from __future__ import annotations

import pytest

from agentbench.api.deps import AppContainer
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import AgentConfig, RegressionVerdict


@pytest.mark.asyncio
async def test_regression_detection_flags_degraded_candidate(
    container: AppContainer,
) -> None:
    tasks = container.task_registry.filter(limit=80)

    baseline_cfg = AgentConfig(
        provider="anthropic",
        model="anthropic/claude-3-5-sonnet-latest",
        model_version="v1",
        enable_judge=False,
    )
    candidate_cfg = AgentConfig(
        provider="anthropic",
        model="anthropic/claude-3-5-sonnet-latest",
        model_version="v2-degraded",
        enable_judge=False,
    )

    base_summary = await container.runner.run_experiment(
        name="baseline-v1",
        description="Strong baseline",
        agent_config=baseline_cfg,
        tasks=tasks,
        use_cache=False,
        simulation_overrides={"pass_probability": 0.95},
        persist_traces=False,
    )
    cand_summary = await container.runner.run_experiment(
        name="candidate-v2",
        description="Degraded candidate",
        agent_config=candidate_cfg,
        tasks=tasks,
        use_cache=False,
        simulation_overrides={"pass_probability": 0.55},
        persist_traces=False,
    )

    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        base_runs, _ = await repo.list_runs(
            experiment_id=base_summary.experiment_id, limit=500
        )
        cand_runs, _ = await repo.list_runs(
            experiment_id=cand_summary.experiment_id, limit=500
        )

    report = container.regression_detector.compare(
        baseline_experiment_id=base_summary.experiment_id,
        candidate_experiment_id=cand_summary.experiment_id,
        baseline_model=baseline_cfg.model,
        candidate_model=candidate_cfg.model,
        baseline_runs=base_runs,
        candidate_runs=cand_runs,
    )

    assert report.paired_tasks == 80
    assert report.overall_verdict == RegressionVerdict.REGRESSION
    assert report.pass_rate_delta < -0.15
    assert report.z_p_value < 0.05
    assert len(report.regressions) > 0
    assert len(report.alerts) > 0
