"""Experiment creation, execution, and 1,000+ run query endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from agentbench.api.deps import AppContainer, get_container
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import (
    ExperimentCreateRequest,
    ExperimentSummary,
    RunStatus,
    StepTraceSchema,
)

router = APIRouter(prefix="/api/v1", tags=["experiments"])


@router.post("/experiments", response_model=ExperimentSummary)
async def create_and_run_experiment(
    payload: ExperimentCreateRequest,
    container: AppContainer = Depends(get_container),
) -> ExperimentSummary:
    tasks = container.task_registry.filter(
        task_ids=payload.task_ids,
        categories=payload.categories,
        limit=payload.limit,
    )
    if not tasks:
        raise HTTPException(status_code=400, detail="No tasks matched selection criteria")

    summary = await container.runner.run_experiment(
        name=payload.name,
        description=payload.description,
        agent_config=payload.agent_config,
        tasks=tasks,
        seeds=payload.seeds,
        tags=payload.tags,
    )
    return summary


@router.get("/experiments", response_model=list[ExperimentSummary])
async def list_experiments(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    container: AppContainer = Depends(get_container),
) -> list[ExperimentSummary]:
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        return await repo.list_experiments(offset=offset, limit=limit)


@router.get("/experiments/{experiment_id}", response_model=dict)
async def get_experiment(
    experiment_id: str,
    container: AppContainer = Depends(get_container),
) -> dict:
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        try:
            summary = await repo.get_experiment_summary(experiment_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    progress = await container.redis.get_progress(experiment_id)
    return {
        "summary": summary.model_dump(mode="json"),
        "progress": progress,
    }


@router.get("/experiments/{experiment_id}/runs", response_model=dict)
async def list_experiment_runs(
    experiment_id: str,
    category: str | None = None,
    passed: bool | None = None,
    status: RunStatus | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    container: AppContainer = Depends(get_container),
) -> dict:
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        records, total = await repo.list_runs(
            experiment_id=experiment_id,
            category=category,
            passed=passed,
            status=status.value if status else None,
            offset=offset,
            limit=limit,
        )
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [r.model_dump(mode="json") for r in records],
    }


@router.get("/runs/{run_id}/traces", response_model=list[StepTraceSchema])
async def get_run_traces(
    run_id: str,
    container: AppContainer = Depends(get_container),
) -> list[StepTraceSchema]:
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        return await repo.get_run_traces(run_id)
