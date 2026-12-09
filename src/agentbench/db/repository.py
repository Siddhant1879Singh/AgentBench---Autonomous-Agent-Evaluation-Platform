"""Persistent repository for tasks, experiments, 1,000+ runs, and calibration data."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from agentbench.db.models import (
    CalibrationRecordModel,
    ExperimentModel,
    HumanLabelModel,
    RunModel,
    StepTraceModel,
    TaskModel,
)
from agentbench.schemas import (
    AgentConfig,
    CalibrationMetrics,
    EvaluationTaskSpec,
    ExperimentSummary,
    HumanLabelInput,
    RunRecord,
    RunStatus,
    StepTraceSchema,
)


def compute_config_hash(config: AgentConfig) -> str:
    """Stable SHA-256 hash of an AgentConfig for reproducibility tracking."""
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class AgentBenchRepository:
    """Async repository encapsulating all database operations."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------
    async def upsert_tasks(self, tasks: list[EvaluationTaskSpec]) -> int:
        if not tasks:
            return 0
        existing_ids_result = await self.session.execute(select(TaskModel.task_id))
        existing_ids = set(existing_ids_result.scalars().all())
        inserted_or_updated = 0

        for task in tasks:
            payload = {
                "task_id": task.task_id,
                "title": task.title,
                "category": task.category.value,
                "difficulty": task.difficulty.value,
                "prompt": task.prompt,
                "system_prompt": task.system_prompt,
                "available_tools": task.available_tools,
                "tool_context": task.tool_context,
                "validators": [v.model_dump(mode="json") for v in task.validators],
                "judge_rubric": task.judge_rubric,
                "reference_answer": task.reference_answer,
                "seed": task.seed,
                "version": task.version,
                "tags": task.tags,
                "content_hash": task.content_hash,
            }
            if task.task_id in existing_ids:
                existing = await self.session.get(TaskModel, task.task_id)
                if existing is not None:
                    for key, value in payload.items():
                        setattr(existing, key, value)
            else:
                self.session.add(TaskModel(**payload))
            inserted_or_updated += 1

        await self.session.flush()
        return inserted_or_updated

    async def list_tasks(
        self,
        category: str | None = None,
        difficulty: str | None = None,
        offset: int = 0,
        limit: int = 500,
    ) -> list[EvaluationTaskSpec]:
        stmt = select(TaskModel)
        if category:
            stmt = stmt.where(TaskModel.category == category)
        if difficulty:
            stmt = stmt.where(TaskModel.difficulty == difficulty)
        stmt = stmt.order_by(TaskModel.task_id).offset(offset).limit(limit)
        result = await self.session.execute(stmt)
        rows = result.scalars().all()
        return [
            EvaluationTaskSpec(
                task_id=r.task_id,
                title=r.title,
                category=r.category,
                difficulty=r.difficulty,
                prompt=r.prompt,
                system_prompt=r.system_prompt,
                available_tools=r.available_tools,
                tool_context=r.tool_context,
                validators=r.validators,
                judge_rubric=r.judge_rubric,
                reference_answer=r.reference_answer,
                seed=r.seed,
                version=r.version,
                tags=r.tags,
                content_hash=r.content_hash,
            )
            for r in rows
        ]

    async def count_tasks(self) -> int:
        result = await self.session.execute(select(func.count(TaskModel.task_id)))
        return int(result.scalar_one())

    # ------------------------------------------------------------------
    # Experiments
    # ------------------------------------------------------------------
    async def create_experiment(
        self,
        name: str,
        description: str,
        agent_config: AgentConfig,
        tags: list[str] | None = None,
        experiment_id: str | None = None,
    ) -> ExperimentModel:
        exp = ExperimentModel(
            experiment_id=experiment_id or f"exp-{uuid.uuid4().hex[:12]}",
            name=name,
            description=description,
            provider=agent_config.provider,
            model=agent_config.model,
            model_version=agent_config.model_version,
            config_hash=compute_config_hash(agent_config),
            agent_config=agent_config.model_dump(mode="json"),
            tags=tags or [],
        )
        self.session.add(exp)
        await self.session.flush()
        return exp

    async def get_experiment(self, experiment_id: str) -> ExperimentModel | None:
        return await self.session.get(ExperimentModel, experiment_id)

    async def list_experiments(self, offset: int = 0, limit: int = 50) -> list[ExperimentSummary]:
        stmt = (
            select(ExperimentModel)
            .order_by(ExperimentModel.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        exps = (await self.session.execute(stmt)).scalars().all()
        summaries: list[ExperimentSummary] = []
        for exp in exps:
            summaries.append(await self.get_experiment_summary(exp.experiment_id))
        return summaries

    async def get_experiment_summary(self, experiment_id: str) -> ExperimentSummary:
        exp = await self.session.get(ExperimentModel, experiment_id)
        if exp is None:
            raise KeyError(f"Experiment '{experiment_id}' not found")

        runs_stmt = select(RunModel).where(RunModel.experiment_id == experiment_id)
        runs = (await self.session.execute(runs_stmt)).scalars().all()

        total_runs = len(runs)
        completed = [r for r in runs if r.status == RunStatus.COMPLETED.value]
        failed = [
            r
            for r in runs
            if r.status in (RunStatus.FAILED.value, RunStatus.TIMED_OUT.value)
        ]

        latencies = [r.latency_ms for r in completed] or [0.0]
        judge_scores = [r.judge_score for r in completed if r.judge_score is not None]
        pass_rate = (
            sum(1 for r in completed if r.passed) / len(completed) if completed else 0.0
        )

        return ExperimentSummary(
            experiment_id=exp.experiment_id,
            name=exp.name,
            description=exp.description,
            provider=exp.provider,
            model=exp.model,
            model_version=exp.model_version,
            config_hash=exp.config_hash,
            agent_config=exp.agent_config,
            total_runs=total_runs,
            completed_runs=len(completed),
            failed_runs=len(failed),
            pass_rate=round(pass_rate, 4),
            avg_score=round(float(np.mean([r.final_score for r in completed])), 4)
            if completed
            else 0.0,
            avg_deterministic_score=round(
                float(np.mean([r.deterministic_score for r in completed])), 4
            )
            if completed
            else 0.0,
            avg_judge_score=round(float(np.mean(judge_scores)), 4)
            if judge_scores
            else 0.0,
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
            p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
            total_tokens=sum(r.prompt_tokens + r.completion_tokens for r in runs),
            total_cost_usd=round(sum(r.cost_usd for r in runs), 6),
            created_at=exp.created_at,
        )

    # ------------------------------------------------------------------
    # Runs & Traces (supports 1,000+ runs cleanly)
    # ------------------------------------------------------------------
    async def save_run(
        self,
        run_data: dict[str, Any],
        traces: list[StepTraceSchema] | None = None,
    ) -> RunModel:
        existing_stmt = select(RunModel).where(
            RunModel.experiment_id == run_data["experiment_id"],
            RunModel.task_id == run_data["task_id"],
            RunModel.seed == run_data["seed"],
        )
        existing = (await self.session.execute(existing_stmt)).scalar_one_or_none()
        if existing is not None:
            for key, value in run_data.items():
                if key != "run_id":
                    setattr(existing, key, value)
            run_model = existing
        else:
            run_model = RunModel(**run_data)
            self.session.add(run_model)

        await self.session.flush()

        if traces:
            for trace in traces:
                self.session.add(
                    StepTraceModel(
                        run_id=run_model.run_id,
                        step_index=trace.step_index,
                        node_name=trace.node_name,
                        action_type=trace.action_type,
                        tool_name=trace.tool_name,
                        tool_input=trace.tool_input,
                        tool_output=trace.tool_output,
                        content=trace.content,
                        latency_ms=trace.latency_ms,
                        prompt_tokens=trace.prompt_tokens,
                        completion_tokens=trace.completion_tokens,
                    )
                )
            await self.session.flush()
        return run_model

    async def save_runs_bulk(self, run_records: list[dict[str, Any]]) -> int:
        """High-throughput bulk insert for large batch experiment runs (1,000+ runs)."""
        if not run_records:
            return 0
        models = [RunModel(**item) for item in run_records]
        self.session.add_all(models)
        await self.session.flush()
        return len(models)

    async def list_runs(
        self,
        experiment_id: str | None = None,
        category: str | None = None,
        passed: bool | None = None,
        status: str | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[RunRecord], int]:
        base = select(RunModel)
        count_stmt = select(func.count(RunModel.run_id))

        if experiment_id is not None:
            base = base.where(RunModel.experiment_id == experiment_id)
            count_stmt = count_stmt.where(RunModel.experiment_id == experiment_id)
        if category is not None:
            base = base.where(RunModel.category == category)
            count_stmt = count_stmt.where(RunModel.category == category)
        if passed is not None:
            base = base.where(RunModel.passed == passed)
            count_stmt = count_stmt.where(RunModel.passed == passed)
        if status is not None:
            base = base.where(RunModel.status == status)
            count_stmt = count_stmt.where(RunModel.status == status)

        total = int((await self.session.execute(count_stmt)).scalar_one())
        rows = (
            await self.session.execute(
                base.order_by(RunModel.created_at.asc(), RunModel.task_id.asc())
                .offset(offset)
                .limit(limit)
            )
        ).scalars().all()

        records = [
            RunRecord(
                run_id=r.run_id,
                experiment_id=r.experiment_id,
                task_id=r.task_id,
                category=r.category,
                seed=r.seed,
                status=RunStatus(r.status),
                final_output=r.final_output,
                tool_calls=r.tool_calls,
                deterministic_score=r.deterministic_score,
                judge_score=r.judge_score,
                final_score=r.final_score,
                passed=r.passed,
                latency_ms=r.latency_ms,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                cost_usd=r.cost_usd,
                error_message=r.error_message,
                cached=r.cached,
                created_at=r.created_at,
            )
            for r in rows
        ]
        return records, total

    async def get_run_traces(self, run_id: str) -> list[StepTraceSchema]:
        stmt = (
            select(StepTraceModel)
            .where(StepTraceModel.run_id == run_id)
            .order_by(StepTraceModel.step_index.asc())
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return [
            StepTraceSchema(
                step_index=t.step_index,
                node_name=t.node_name,
                action_type=t.action_type,
                tool_name=t.tool_name,
                tool_input=t.tool_input,
                tool_output=t.tool_output,
                content=t.content,
                latency_ms=t.latency_ms,
                prompt_tokens=t.prompt_tokens,
                completion_tokens=t.completion_tokens,
            )
            for t in rows
        ]

    # ------------------------------------------------------------------
    # Human Labels & Calibration
    # ------------------------------------------------------------------
    async def upsert_human_labels(self, labels: list[HumanLabelInput]) -> int:
        count = 0
        for label in labels:
            existing = await self.session.get(HumanLabelModel, label.sample_id)
            payload = {
                "sample_id": label.sample_id,
                "task_id": label.task_id,
                "category": label.category.value,
                "prompt": label.prompt,
                "agent_output": label.agent_output,
                "deterministic_score": label.deterministic_score,
                "human_passed": label.human_passed,
                "human_score": label.human_score,
                "annotator_id": label.annotator_id,
                "notes": label.notes,
            }
            if existing is not None:
                for k, v in payload.items():
                    setattr(existing, k, v)
            else:
                self.session.add(HumanLabelModel(**payload))
            count += 1
        await self.session.flush()
        return count

    async def list_human_labels(self) -> list[HumanLabelInput]:
        rows = (
            await self.session.execute(
                select(HumanLabelModel).order_by(HumanLabelModel.sample_id.asc())
            )
        ).scalars().all()
        return [
            HumanLabelInput(
                sample_id=r.sample_id,
                task_id=r.task_id,
                category=r.category,
                prompt=r.prompt,
                agent_output=r.agent_output,
                deterministic_score=r.deterministic_score,
                human_passed=r.human_passed,
                human_score=r.human_score,
                annotator_id=r.annotator_id,
                notes=r.notes,
            )
            for r in rows
        ]

    async def save_calibration_record(
        self, judge_model: str, metrics: CalibrationMetrics
    ) -> CalibrationRecordModel:
        rec = CalibrationRecordModel(
            calibration_id=f"cal-{uuid.uuid4().hex[:12]}",
            judge_model=judge_model,
            sample_count=metrics.sample_count,
            baseline_agreement=metrics.baseline_agreement,
            calibrated_agreement=metrics.calibrated_agreement,
            cohens_kappa=metrics.cohens_kappa,
            pearson_r=metrics.pearson_r,
            spearman_rho=metrics.spearman_rho,
            optimal_deterministic_weight=metrics.optimal_deterministic_weight,
            optimal_judge_weight=metrics.optimal_judge_weight,
            optimal_pass_threshold=metrics.optimal_pass_threshold,
            judge_score_bias=metrics.judge_score_bias,
            confusion_matrix=metrics.confusion_matrix,
            category_agreement=metrics.category_agreement,
        )
        self.session.add(rec)
        await self.session.flush()
        return rec
