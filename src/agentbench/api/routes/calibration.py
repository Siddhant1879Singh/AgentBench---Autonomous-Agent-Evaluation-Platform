"""Human-judge calibration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from agentbench.api.deps import AppContainer, get_container
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import CalibrationMetrics, HumanLabelInput
from agentbench.scoring.calibration import default_calibration_dataset

router = APIRouter(prefix="/api/v1/calibration", tags=["calibration"])


class CalibrationRunRequest(BaseModel):
    judge_model: str | None = None
    use_default_dataset_if_empty: bool = True


@router.post("/labels", response_model=dict)
async def upload_human_labels(
    labels: list[HumanLabelInput],
    container: AppContainer = Depends(get_container),
) -> dict:
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        count = await repo.upsert_human_labels(labels)
    return {"upserted": count}


@router.post("/run", response_model=CalibrationMetrics)
async def run_calibration(
    payload: CalibrationRunRequest,
    container: AppContainer = Depends(get_container),
) -> CalibrationMetrics:
    judge_model = payload.judge_model or container.settings.judge_model
    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        labels = await repo.list_human_labels()
        if not labels and payload.use_default_dataset_if_empty:
            labels = default_calibration_dataset()
            await repo.upsert_human_labels(labels)

    metrics = await container.calibrator.calibrate(labels=labels, judge_model=judge_model)

    async with container.db.session() as session:
        repo = AgentBenchRepository(session)
        await repo.save_calibration_record(judge_model=judge_model, metrics=metrics)

    return metrics
