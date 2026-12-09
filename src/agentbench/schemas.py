"""Pydantic v2 domain models and API contracts for AgentBench."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskCategory(str, Enum):
    CODING = "coding"
    TOOL_USE = "tool_use"
    REASONING = "reasoning"
    DATA_EXTRACTION = "data_extraction"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ValidatorType(str, Enum):
    EXACT_MATCH = "exact_match"
    REGEX = "regex"
    JSON_SCHEMA = "json_schema"
    PYTHON_UNIT_TEST = "python_unit_test"
    TOOL_TRAJECTORY = "tool_trajectory"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class RegressionVerdict(str, Enum):
    REGRESSION = "regression"
    IMPROVEMENT = "improvement"
    NEUTRAL = "neutral"


class ValidatorSpec(BaseModel):
    """Specification for a deterministic validator attached to a task."""

    type: ValidatorType
    config: dict[str, Any] = Field(default_factory=dict)
    weight: float = 1.0


class EvaluationTaskSpec(BaseModel):
    """Reproducible evaluation task definition."""

    task_id: str
    title: str
    category: TaskCategory
    difficulty: Difficulty = Difficulty.MEDIUM
    prompt: str
    system_prompt: str = (
        "You are an autonomous problem-solving agent. Use tools when helpful and "
        "return a concise, exact final answer."
    )
    available_tools: list[str] = Field(default_factory=list)
    tool_context: dict[str, Any] = Field(default_factory=dict)
    validators: list[ValidatorSpec] = Field(default_factory=list)
    judge_rubric: str = (
        "Evaluate correctness, completeness, adherence to constraints, and clarity."
    )
    reference_answer: str = ""
    seed: int = 42
    version: str = "1.0.0"
    tags: list[str] = Field(default_factory=list)
    content_hash: str = ""


class AgentConfig(BaseModel):
    """Exact model and agent configuration snapshot for reproducible runs."""

    provider: str
    model: str
    model_version: str = "latest"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    max_steps: int = 8
    seed: int = 42
    system_prompt_override: str | None = None
    enable_judge: bool = True
    judge_model: str = "openai/gpt-4o-mini"
    deterministic_weight: float = 0.60
    judge_weight: float = 0.40
    pass_threshold: float = 0.70
    extra_params: dict[str, Any] = Field(default_factory=dict)


class StepTraceSchema(BaseModel):
    """Single step captured inside the LangGraph agent loop."""

    step_index: int
    node_name: str
    action_type: str  # "llm_call" | "tool_call" | "final_answer"
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: str | None = None
    content: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ValidatorResult(BaseModel):
    """Result from a single deterministic validator."""

    validator_type: ValidatorType
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str = ""


class JudgeScoreResult(BaseModel):
    """Structured output from the LLM-as-a-Judge scorer."""

    judge_model: str
    raw_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    criteria_scores: dict[str, float] = Field(default_factory=dict)
    rationale: str = ""
    calibrated_score: float = Field(ge=0.0, le=1.0, default=0.0)


class HybridEvaluationResult(BaseModel):
    """Combined deterministic + LLM-as-a-Judge evaluation outcome."""

    deterministic_score: float = Field(ge=0.0, le=1.0)
    deterministic_passed: bool
    validator_results: list[ValidatorResult] = Field(default_factory=list)
    judge_result: JudgeScoreResult | None = None
    final_score: float = Field(ge=0.0, le=1.0)
    passed: bool


class ExperimentCreateRequest(BaseModel):
    """Request payload to create and optionally start an evaluation experiment."""

    name: str
    description: str = ""
    agent_config: AgentConfig
    task_ids: list[str] | None = None
    categories: list[TaskCategory] | None = None
    limit: int | None = None
    seeds: list[int] = Field(default_factory=lambda: [42])
    tags: list[str] = Field(default_factory=list)


class ExperimentSummary(BaseModel):
    """Persisted experiment summary with aggregate metrics."""

    model_config = ConfigDict(from_attributes=True)

    experiment_id: str
    name: str
    description: str
    provider: str
    model: str
    model_version: str
    config_hash: str
    agent_config: dict[str, Any]
    total_runs: int = 0
    completed_runs: int = 0
    failed_runs: int = 0
    pass_rate: float = 0.0
    avg_score: float = 0.0
    avg_deterministic_score: float = 0.0
    avg_judge_score: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    created_at: datetime


class RunRecord(BaseModel):
    """Individual task execution record inside an experiment."""

    model_config = ConfigDict(from_attributes=True)

    run_id: str
    experiment_id: str
    task_id: str
    category: str
    seed: int
    status: RunStatus
    final_output: str = ""
    tool_calls: list[str] = Field(default_factory=list)
    deterministic_score: float = 0.0
    judge_score: float | None = None
    final_score: float = 0.0
    passed: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error_message: str | None = None
    cached: bool = False
    created_at: datetime


class CategoryDelta(BaseModel):
    category: str
    baseline_runs: int
    candidate_runs: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_avg_score: float
    candidate_avg_score: float
    score_delta: float
    p_value: float
    verdict: RegressionVerdict


class TaskFlip(BaseModel):
    task_id: str
    category: str
    baseline_passed: bool
    candidate_passed: bool
    baseline_score: float
    candidate_score: float
    flip_type: str  # "PASS_TO_FAIL" | "FAIL_TO_PASS"


class RegressionReport(BaseModel):
    """Statistical comparison between a baseline and candidate experiment."""

    baseline_experiment_id: str
    candidate_experiment_id: str
    baseline_model: str
    candidate_model: str
    paired_tasks: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_avg_score: float
    candidate_avg_score: float
    score_delta: float
    z_stat: float
    z_p_value: float
    welch_t_stat: float
    welch_p_value: float
    mcnemar_p_value: float
    p50_latency_delta_ms: float
    p95_latency_delta_ms: float
    cost_delta_usd: float
    overall_verdict: RegressionVerdict
    category_breakdown: list[CategoryDelta] = Field(default_factory=list)
    regressions: list[TaskFlip] = Field(default_factory=list)
    improvements: list[TaskFlip] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)


class HumanLabelInput(BaseModel):
    """Human evaluation annotation used for judge calibration."""

    sample_id: str
    task_id: str
    category: TaskCategory
    prompt: str
    agent_output: str
    deterministic_score: float = Field(ge=0.0, le=1.0)
    human_passed: bool
    human_score: float = Field(ge=0.0, le=1.0)
    annotator_id: str = "annotator-1"
    notes: str = ""


class CalibrationMetrics(BaseModel):
    """Result of calibrating LLM-as-a-Judge + hybrid weights against human labels."""

    sample_count: int
    train_count: int
    validation_count: int
    baseline_agreement: float
    calibrated_agreement: float
    cohens_kappa: float
    pearson_r: float
    spearman_rho: float
    optimal_deterministic_weight: float
    optimal_judge_weight: float
    optimal_pass_threshold: float
    judge_score_bias: float
    confusion_matrix: dict[str, int]
    meets_target_80_pct: bool
    category_agreement: dict[str, float] = Field(default_factory=dict)
