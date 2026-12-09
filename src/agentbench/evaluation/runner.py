"""High-throughput experiment runner supporting 1,000+ persistent runs with Redis caching."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from agentbench.agent.graph import LangGraphAgentRunner
from agentbench.cache.redis_store import RedisStore
from agentbench.db.repository import AgentBenchRepository, compute_config_hash
from agentbench.db.session import DatabaseManager
from agentbench.schemas import (
    AgentConfig,
    EvaluationTaskSpec,
    ExperimentSummary,
    RunStatus,
)
from agentbench.scoring.judge import HybridScorer


class ExperimentRunner:
    """Orchestrates parallel evaluation of tasks across providers and seeds."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        redis_store: RedisStore,
        agent_runner: LangGraphAgentRunner,
        scorer: HybridScorer,
        concurrency: int = 16,
    ) -> None:
        self.db_manager = db_manager
        self.redis_store = redis_store
        self.agent_runner = agent_runner
        self.scorer = scorer
        self.concurrency = concurrency

    async def run_experiment(
        self,
        name: str,
        description: str,
        agent_config: AgentConfig,
        tasks: list[EvaluationTaskSpec],
        seeds: list[int] | None = None,
        tags: list[str] | None = None,
        use_cache: bool = True,
        bias_offset: float = 0.0,
        simulation_overrides: dict[str, Any] | None = None,
        persist_traces: bool = True,
    ) -> ExperimentSummary:
        active_seeds = seeds or [agent_config.seed]
        config_hash = compute_config_hash(agent_config)

        async with self.db_manager.session() as session:
            repo = AgentBenchRepository(session)
            await repo.upsert_tasks(tasks)
            exp = await repo.create_experiment(
                name=name,
                description=description,
                agent_config=agent_config,
                tags=tags,
            )
            experiment_id = exp.experiment_id

        jobs = [
            {"task": task, "seed": seed}
            for task in tasks
            for seed in active_seeds
        ]
        total_jobs = len(jobs)
        queue_name = f"agentbench:jobs:{experiment_id}"
        await self.redis_store.enqueue_jobs(
            queue_name,
            [{"task_id": j["task"].task_id, "seed": j["seed"]} for j in jobs],
        )
        await self.redis_store.update_progress(experiment_id, total_jobs, 0, 0)

        semaphore = asyncio.Semaphore(self.concurrency)
        completed_count = 0
        failed_count = 0
        counter_lock = asyncio.Lock()

        async def execute_one(task: EvaluationTaskSpec, seed: int) -> dict[str, Any]:
            nonlocal completed_count, failed_count
            async with semaphore:
                cache_key = RedisStore.build_cache_key(task.content_hash, config_hash, seed)
                if use_cache:
                    cached_payload = await self.redis_store.get_cached_run(cache_key)
                    if cached_payload is not None:
                        async with counter_lock:
                            completed_count += 1
                            await self.redis_store.update_progress(
                                experiment_id, total_jobs, completed_count, failed_count
                            )
                        return {
                            "run_id": f"run-{uuid.uuid4().hex[:12]}",
                            "experiment_id": experiment_id,
                            "task_id": task.task_id,
                            "category": task.category.value,
                            "seed": seed,
                            "status": RunStatus.COMPLETED.value,
                            "cached": True,
                            "traces": [],
                            **cached_payload,
                        }

                try:
                    exec_out = await self.agent_runner.run_task(
                        task=task,
                        config=agent_config,
                        seed=seed,
                        simulation_overrides=simulation_overrides,
                    )
                    eval_out = await self.scorer.evaluate(
                        task=task,
                        config=agent_config,
                        output=exec_out.final_output,
                        tool_calls=exec_out.tool_calls,
                        bias_offset=bias_offset,
                        seed=seed,
                    )
                    payload = {
                        "final_output": exec_out.final_output,
                        "tool_calls": exec_out.tool_calls,
                        "deterministic_score": eval_out.deterministic_score,
                        "validator_results": [
                            v.model_dump(mode="json") for v in eval_out.validator_results
                        ],
                        "judge_score": (
                            eval_out.judge_result.calibrated_score
                            if eval_out.judge_result
                            else None
                        ),
                        "judge_rationale": (
                            eval_out.judge_result.rationale
                            if eval_out.judge_result
                            else None
                        ),
                        "judge_criteria": (
                            eval_out.judge_result.criteria_scores
                            if eval_out.judge_result
                            else None
                        ),
                        "final_score": eval_out.final_score,
                        "passed": eval_out.passed,
                        "latency_ms": exec_out.latency_ms,
                        "prompt_tokens": exec_out.prompt_tokens,
                        "completion_tokens": exec_out.completion_tokens,
                        "cost_usd": exec_out.cost_usd,
                        "error_message": None,
                    }
                    if use_cache:
                        await self.redis_store.set_cached_run(cache_key, payload)

                    async with counter_lock:
                        completed_count += 1
                        await self.redis_store.update_progress(
                            experiment_id, total_jobs, completed_count, failed_count
                        )

                    return {
                        "run_id": f"run-{uuid.uuid4().hex[:12]}",
                        "experiment_id": experiment_id,
                        "task_id": task.task_id,
                        "category": task.category.value,
                        "seed": seed,
                        "status": RunStatus.COMPLETED.value,
                        "cached": False,
                        "traces": exec_out.traces if persist_traces else [],
                        **payload,
                    }
                except Exception as exc:
                    async with counter_lock:
                        failed_count += 1
                        await self.redis_store.update_progress(
                            experiment_id, total_jobs, completed_count, failed_count
                        )
                    return {
                        "run_id": f"run-{uuid.uuid4().hex[:12]}",
                        "experiment_id": experiment_id,
                        "task_id": task.task_id,
                        "category": task.category.value,
                        "seed": seed,
                        "status": RunStatus.FAILED.value,
                        "final_output": "",
                        "tool_calls": [],
                        "deterministic_score": 0.0,
                        "validator_results": [],
                        "judge_score": None,
                        "judge_rationale": None,
                        "judge_criteria": None,
                        "final_score": 0.0,
                        "passed": False,
                        "latency_ms": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cost_usd": 0.0,
                        "error_message": str(exc),
                        "cached": False,
                        "traces": [],
                    }

        results = await asyncio.gather(*(execute_one(j["task"], j["seed"]) for j in jobs))

        # Persist all runs (and optionally step traces) in batches for high-throughput 1,000+ run scale
        async with self.db_manager.session() as session:
            repo = AgentBenchRepository(session)
            if persist_traces:
                for item in results:
                    traces = item.pop("traces", [])
                    await repo.save_run(item, traces=traces)
            else:
                for item in results:
                    item.pop("traces", None)
                await repo.save_runs_bulk(results)
            summary = await repo.get_experiment_summary(experiment_id)

        return summary
