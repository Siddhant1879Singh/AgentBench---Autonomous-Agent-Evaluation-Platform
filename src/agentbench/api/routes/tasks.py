"""Task catalog and seeding endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from agentbench.api.deps import AppContainer, get_container
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import Difficulty, EvaluationTaskSpec, TaskCategory

router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])


@router.get("", response_model=dict)
async def list_tasks(
    category: TaskCategory | None = None,
    difficulty: Difficulty | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    container: AppContainer = Depends(get_container),
) -> dict:
    filtered = container.task_registry.filter(
        categories=[category] if category else None,
        difficulty=difficulty,
    )
    page = filtered[offset : offset + limit]
    return {
        "total": len(filtered),
        "category_counts": container.task_registry.category_counts(),
        "items": [t.model_dump(mode="json") for t in page],
    }


@router.get("/{task_id}", response_model=EvaluationTaskSpec)
async def get_task(
    task_id: str,
    container: AppContainer = Depends(get_container),
) -> EvaluationTaskSpec:
    return container.task_registry.get(task_id)


@router.post("/seed", response_model=dict)
async def seed_tasks(
    container: AppContainer = Depends(get_container),
) -> dict:
    tasks = container.task_registry.all()
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        count = await repo.upsert_tasks(tasks)
    return {
        "seeded_count": count,
        "category_counts": container.task_registry.category_counts(),
    }
