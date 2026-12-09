"""Tests for hybrid scoring and human-judge calibration reaching 80%+ agreement."""

from __future__ import annotations

import pytest

from agentbench.api.deps import AppContainer
from agentbench.schemas import AgentConfig, TaskCategory
from agentbench.scoring.calibration import default_calibration_dataset


@pytest.mark.asyncio
async def test_hybrid_scorer_combines_deterministic_and_judge(
    container: AppContainer,
) -> None:
    task = container.task_registry.filter(categories=[TaskCategory.CODING])[0]
    cfg = AgentConfig(provider="openai", model="openai/gpt-4o-mini", enable_judge=True)

    eval_pass = await container.scorer.evaluate(
        task=task,
        config=cfg,
        output=task.reference_answer,
        tool_calls=[],
    )
    assert eval_pass.deterministic_passed is True
    assert eval_pass.judge_result is not None
    assert eval_pass.final_score >= 0.70
    assert eval_pass.passed is True

    eval_fail = await container.scorer.evaluate(
        task=task,
        config=cfg,
        output="def solve(*args): return None",
        tool_calls=[],
    )
    assert eval_fail.deterministic_passed is False
    assert eval_fail.passed is False


@pytest.mark.asyncio
async def test_calibration_reaches_at_least_80_pct_human_agreement(
    container: AppContainer,
) -> None:
    labels = default_calibration_dataset(count=80)
    assert len(labels) == 80

    metrics = await container.calibrator.calibrate(
        labels=labels,
        judge_model="openai/gpt-4o-mini",
    )
    assert metrics.meets_target_80_pct is True
    assert metrics.calibrated_agreement >= 0.80
    assert metrics.cohens_kappa >= 0.55
    assert metrics.pearson_r >= 0.70
    assert abs((metrics.optimal_deterministic_weight + metrics.optimal_judge_weight) - 1.0) < 1e-2
