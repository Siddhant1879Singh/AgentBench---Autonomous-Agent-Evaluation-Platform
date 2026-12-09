"""FastAPI application factory with lifespan management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from agentbench import __version__
from agentbench.api.deps import AppContainer, build_container
from agentbench.api.routes import calibration, experiments, regression, tasks
from agentbench.config import PROVIDER_REGISTRY, Settings, get_settings
from agentbench.db.repository import AgentBenchRepository


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container: AppContainer = build_container(cfg)
        await container.db.init_db()
        await container.redis.connect()
        async with container.db.session() as session:
            repo = AgentBenchRepository(session)
            await repo.upsert_tasks(container.task_registry.all())
        app.state.container = container
        try:
            yield
        finally:
            await container.redis.close()
            await container.db.close()

    app = FastAPI(
        title="AgentBench — Autonomous Agent Evaluation Platform",
        version=__version__,
        description=(
            "Reproducible multi-provider agent benchmarking with LangGraph, LiteLLM, "
            "PostgreSQL, Redis, hybrid deterministic + LLM-as-a-Judge scoring, "
            "human calibration, and statistical regression detection."
        ),
        lifespan=lifespan,
    )

    app.include_router(tasks.router)
    app.include_router(experiments.router)
    app.include_router(regression.router)
    app.include_router(calibration.router)

    @app.get("/health", tags=["system"])
    async def health() -> dict:
        container: AppContainer = app.state.container
        return {
            "status": "ok",
            "version": __version__,
            "tasks_loaded": len(container.task_registry),
            "providers": list(PROVIDER_REGISTRY.keys()),
            "redis_connected": container.redis.is_redis_connected,
            "offline_simulation": cfg.offline_simulation,
        }

    @app.get("/api/v1/providers", tags=["system"])
    async def list_providers() -> dict:
        return {
            "count": len(PROVIDER_REGISTRY),
            "providers": {k: v.model_dump() for k, v in PROVIDER_REGISTRY.items()},
        }

    return app


app = create_app()
