"""Regression comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from agentbench.api.deps import AppContainer, get_container
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import RegressionReport

router = APIRouter(prefix="/api/v1/regression", tags=["regression"])


class RegressionCompareRequest(BaseModel):
    baseline_experiment_id: str
    candidate_experiment_id: str


@router.post("/compare", response_model=RegressionReport)
async def compare_experiments(
    payload: RegressionCompareRequest,
    container: AppContainer = Depends(get_container),
) -> RegressionReport:
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        baseline_exp = await repo.get_experiment(payload.baseline_experiment_id)
        candidate_exp = await repo.get_experiment(payload.candidate_experiment_id)
        if baseline_exp is None or candidate_exp is None:
            raise HTTPException(status_code=404, detail="Experiment not found")
        baseline_runs, _ = await repo.list_runs(
            experiment_id=payload.baseline_experiment_id, limit=10000
        )
        candidate_runs, _ = await repo.list_runs(
            experiment_id=payload.candidate_experiment_id, limit=10000
        )

    try:
        return container.regression_detector.compare(
            baseline_experiment_id=baseline_exp.experiment_id,
            candidate_experiment_id=candidate_exp.experiment_id,
            baseline_model=baseline_exp.model,
            candidate_model=candidate_exp.model,
            baseline_runs=baseline_runs,
            candidate_runs=candidate_runs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
