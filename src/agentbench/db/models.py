"""SQLAlchemy 2.0 ORM models for PostgreSQL / SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all AgentBench tables."""


class TaskModel(Base):
    __tablename__ = "tasks"

    task_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    category: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    difficulty: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    available_tools: Mapped[list[str]] = mapped_column(JSON, default=list)
    tool_context: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    validators: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    judge_rubric: Mapped[str] = mapped_column(Text, nullable=False)
    reference_answer: Mapped[str] = mapped_column(Text, default="")
    seed: Mapped[int] = mapped_column(Integer, default=42)
    version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ExperimentModel(Base):
    __tablename__ = "experiments"

    experiment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), index=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    provider: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), default="latest")
    config_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    agent_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )

    runs: Mapped[list[RunModel]] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
    )


class RunModel(Base):
    __tablename__ = "runs"
    __table_args__ = (
        UniqueConstraint("experiment_id", "task_id", "seed", name="uq_exp_task_seed"),
        Index("ix_runs_exp_category", "experiment_id", "category"),
        Index("ix_runs_exp_passed", "experiment_id", "passed"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("experiments.experiment_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    task_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("tasks.task_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    category: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    final_output: Mapped[str] = mapped_column(Text, default="")
    tool_calls: Mapped[list[str]] = mapped_column(JSON, default=list)
    deterministic_score: Mapped[float] = mapped_column(Float, default=0.0)
    validator_results: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    judge_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    judge_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    judge_criteria: Mapped[dict[str, float] | None] = mapped_column(JSON, nullable=True)
    final_score: Mapped[float] = mapped_column(Float, default=0.0)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )

    experiment: Mapped[ExperimentModel] = relationship(back_populates="runs")
    traces: Mapped[list[StepTraceModel]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="StepTraceModel.step_index",
    )


class StepTraceModel(Base):
    __tablename__ = "step_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("runs.run_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    step_index: Mapped[int] = mapped_column(Integer, nullable=False)
    node_name: Mapped[str] = mapped_column(String(64), nullable=False)
    action_type: Mapped[str] = mapped_column(String(32), nullable=False)
    tool_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_input: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    tool_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    content: Mapped[str] = mapped_column(Text, default="")
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)

    run: Mapped[RunModel] = relationship(back_populates="traces")


class HumanLabelModel(Base):
    __tablename__ = "human_labels"

    sample_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    category: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    agent_output: Mapped[str] = mapped_column(Text, nullable=False)
    deterministic_score: Mapped[float] = mapped_column(Float, nullable=False)
    human_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    human_score: Mapped[float] = mapped_column(Float, nullable=False)
    annotator_id: Mapped[str] = mapped_column(String(64), default="annotator-1")
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class CalibrationRecordModel(Base):
    __tablename__ = "calibration_records"

    calibration_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    judge_model: Mapped[str] = mapped_column(String(128), nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    baseline_agreement: Mapped[float] = mapped_column(Float, nullable=False)
    calibrated_agreement: Mapped[float] = mapped_column(Float, nullable=False)
    cohens_kappa: Mapped[float] = mapped_column(Float, nullable=False)
    pearson_r: Mapped[float] = mapped_column(Float, nullable=False)
    spearman_rho: Mapped[float] = mapped_column(Float, nullable=False)
    optimal_deterministic_weight: Mapped[float] = mapped_column(Float, nullable=False)
    optimal_judge_weight: Mapped[float] = mapped_column(Float, nullable=False)
    optimal_pass_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    judge_score_bias: Mapped[float] = mapped_column(Float, default=0.0)
    confusion_matrix: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    category_agreement: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
