"""Typer CLI for AgentBench task seeding, benchmark runs, calibration, and regression checks."""

from __future__ import annotations

import asyncio
import json

import typer
from rich.console import Console
from rich.table import Table

from agentbench.api.deps import build_container
from agentbench.config import PROVIDER_REGISTRY, Settings, get_settings, resolve_provider
from agentbench.db.repository import AgentBenchRepository
from agentbench.schemas import AgentConfig, TaskCategory
from agentbench.scoring.calibration import default_calibration_dataset
from agentbench.tasks.registry import TaskRegistry

app = typer.Typer(name="agentbench", help="AgentBench Autonomous Agent Evaluation CLI")
console = Console()


@app.command("tasks-summary")
def tasks_summary() -> None:
    """Materialize and summarize the 200+ task evaluation suite."""
    registry = TaskRegistry.load_default()
    table = Table(title=f"AgentBench Task Suite ({len(registry)} tasks)")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    for cat, cnt in sorted(registry.category_counts().items()):
        table.add_row(cat, str(cnt))
    console.print(table)


@app.command("providers")
def list_providers() -> None:
    """Show the 4 registered LLM providers and supported models."""
    table = Table(title="Registered LLM Providers")
    table.add_column("Provider")
    table.add_column("Default Model")
    table.add_column("RPM Limit", justify="right")
    for spec in PROVIDER_REGISTRY.values():
        table.add_row(spec.name, spec.default_model, str(spec.rate_limit_rpm))
    console.print(table)


@app.command("run-benchmark")
def run_benchmark(
    name: str = typer.Option("cli-benchmark", help="Experiment name"),
    model: str = typer.Option("openai/gpt-4o-mini", help="LiteLLM model ID"),
    category: TaskCategory | None = typer.Option(None, help="Filter category"),
    limit: int | None = typer.Option(None, help="Max tasks to execute"),
    seeds: str = typer.Option("42", help="Comma-separated seeds (e.g. 42,43,44)"),
    offline: bool = typer.Option(True, help="Use deterministic offline simulation"),
    db_url: str = typer.Option("sqlite+aiosqlite:///./agentbench.db", help="Database URL"),
) -> None:
    """Execute a reproducible benchmark experiment."""

    async def _exec() -> None:
        settings = Settings(database_url=db_url, offline_simulation=offline)
        container = build_container(settings)
        await container.db.init_db()
        await container.redis.connect()
        try:
            spec = resolve_provider(model)
            seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
            tasks = container.task_registry.filter(
                categories=[category] if category else None,
                limit=limit,
            )
            cfg = AgentConfig(provider=spec.name, model=model, seed=seed_list[0])
            summary = await container.runner.run_experiment(
                name=name,
                description=f"CLI run for {model}",
                agent_config=cfg,
                tasks=tasks,
                seeds=seed_list,
            )
            console.print_json(json.dumps(summary.model_dump(mode="json")))
        finally:
            await container.redis.close()
            await container.db.close()

    asyncio.run(_exec())


@app.command("calibrate")
def calibrate_judge(
    judge_model: str = typer.Option("openai/gpt-4o-mini", help="Judge model ID"),
    offline: bool = typer.Option(True, help="Use offline simulation"),
    db_url: str = typer.Option("sqlite+aiosqlite:///./agentbench.db", help="Database URL"),
) -> None:
    """Calibrate LLM-as-a-Judge against human gold labels and verify >=80% agreement."""

    async def _exec() -> None:
        settings = Settings(database_url=db_url, offline_simulation=offline)
        container = build_container(settings)
        await container.db.init_db()
        try:
            labels = default_calibration_dataset()
            metrics = await container.calibrator.calibrate(labels=labels, judge_model=judge_model)
            async with container.db.session() as session:
                repo = AgentBenchRepository(session)
                await repo.upsert_human_labels(labels)
                await repo.save_calibration_record(judge_model, metrics)
            console.print_json(json.dumps(metrics.model_dump(mode="json")))
        finally:
            await container.db.close()

    asyncio.run(_exec())


@app.command("compare")
def compare_experiments(
    baseline_id: str,
    candidate_id: str,
    db_url: str = typer.Option("sqlite+aiosqlite:///./agentbench.db", help="Database URL"),
) -> None:
    """Run statistical regression detection between two experiments."""

    async def _exec() -> None:
        settings = get_settings().model_copy(update={"database_url": db_url})
        container = build_container(settings)
        await container.db.init_db()
        try:
            async with container.db.session() as session:
                repo = AgentBenchRepository(session)
                b_exp = await repo.get_experiment(baseline_id)
                c_exp = await repo.get_experiment(candidate_id)
                if not b_exp or not c_exp:
                    raise typer.BadParameter("Baseline or candidate experiment ID not found")
                b_runs, _ = await repo.list_runs(experiment_id=baseline_id, limit=10000)
                c_runs, _ = await repo.list_runs(experiment_id=candidate_id, limit=10000)
            report = container.regression_detector.compare(
                baseline_experiment_id=baseline_id,
                candidate_experiment_id=candidate_id,
                baseline_model=b_exp.model,
                candidate_model=c_exp.model,
                baseline_runs=b_runs,
                candidate_runs=c_runs,
            )
            console.print_json(json.dumps(report.model_dump(mode="json")))
        finally:
            await container.db.close()

    asyncio.run(_exec())


if __name__ == "__main__":
    app()
