"""Shared FastAPI application state and dependencies."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from agentbench.agent.graph import LangGraphAgentRunner
from agentbench.cache.redis_store import RedisStore
from agentbench.config import Settings
from agentbench.db.session import DatabaseManager
from agentbench.evaluation.regression import RegressionDetector
from agentbench.evaluation.runner import ExperimentRunner
from agentbench.providers.litellm_client import LiteLLMClient
from agentbench.scoring.calibration import JudgeCalibrator
from agentbench.scoring.judge import HybridScorer, LLMJudge
from agentbench.scoring.validators import DeterministicEvaluator
from agentbench.tasks.registry import TaskRegistry


@dataclass
class AppContainer:
    settings: Settings
    db: DatabaseManager
    redis: RedisStore
    task_registry: TaskRegistry
    llm_client: LiteLLMClient
    agent_runner: LangGraphAgentRunner
    judge: LLMJudge
    scorer: HybridScorer
    calibrator: JudgeCalibrator
    runner: ExperimentRunner
    regression_detector: RegressionDetector


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def build_container(settings: Settings) -> AppContainer:
    db = DatabaseManager(settings.database_url)
    redis = RedisStore(settings.redis_url, ttl_seconds=settings.cache_ttl_seconds)
    task_registry = TaskRegistry.load_default()
    llm_client = LiteLLMClient(
        redis_store=redis,
        offline_simulation=settings.offline_simulation,
    )
    agent_runner = LangGraphAgentRunner(llm_client=llm_client)
    det_eval = DeterministicEvaluator(timeout_seconds=settings.execution_timeout_seconds)
    judge = LLMJudge(llm_client=llm_client)
    scorer = HybridScorer(deterministic_evaluator=det_eval, llm_judge=judge)
    calibrator = JudgeCalibrator(judge=judge)
    runner = ExperimentRunner(
        db_manager=db,
        redis_store=redis,
        agent_runner=agent_runner,
        scorer=scorer,
        concurrency=settings.default_concurrency,
    )
    regression_detector = RegressionDetector(
        pass_rate_drop_threshold=settings.regression_pass_rate_drop_threshold,
        p_value_threshold=settings.regression_p_value_threshold,
    )
    return AppContainer(
        settings=settings,
        db=db,
        redis=redis,
        task_registry=task_registry,
        llm_client=llm_client,
        agent_runner=agent_runner,
        judge=judge,
        scorer=scorer,
        calibrator=calibrator,
        runner=runner,
        regression_detector=regression_detector,
    )
