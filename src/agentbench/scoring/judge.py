"""LLM-as-a-Judge scorer and Hybrid (Deterministic + Judge) evaluator."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from agentbench.providers.litellm_client import LiteLLMClient
from agentbench.schemas import (
    AgentConfig,
    EvaluationTaskSpec,
    HybridEvaluationResult,
    JudgeScoreResult,
)
from agentbench.scoring.validators import DeterministicEvaluator, strip_markdown_fences


class LLMJudge:
    """Structured rubric grader powered by LiteLLM."""

    def __init__(self, llm_client: LiteLLMClient) -> None:
        self.llm_client = llm_client

    async def grade(
        self,
        judge_model: str,
        prompt: str,
        reference_answer: str,
        agent_output: str,
        rubric: str,
        deterministic_score: float,
        bias_offset: float = 0.0,
        seed: int = 42,
    ) -> JudgeScoreResult:
        judge_prompt = (
            "You are an impartial evaluation judge. Score the AGENT_OUTPUT from 0.0 to 1.0.\n"
            f"RUBRIC: {rubric}\n"
            f"TASK_PROMPT: {prompt}\n"
            f"REFERENCE_ANSWER: {reference_answer}\n"
            f"AGENT_OUTPUT: {agent_output}\n"
            f"DETERMINISTIC_SCORE: {deterministic_score:.3f}\n\n"
            "Return strict JSON with keys: `score` (float 0..1), `passed` (bool), "
            "`criteria_scores` (object of floats), and `rationale` (short string)."
        )
        res = await self.llm_client.complete(
            model=judge_model,
            messages=[
                {
                    "role": "system",
                    "content": "Respond ONLY with valid JSON matching the requested schema.",
                },
                {"role": "user", "content": judge_prompt},
            ],
            temperature=0.0,
            max_tokens=512,
            seed=seed,
            simulation_context={"is_judge": True},
        )

        cleaned = strip_markdown_fences(res.content)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            data = {
                "score": deterministic_score,
                "passed": deterministic_score >= 0.7,
                "criteria_scores": {"fallback": deterministic_score},
                "rationale": "Fallback score due to non-JSON judge output.",
            }

        raw_score = float(min(1.0, max(0.0, data.get("score", deterministic_score))))
        calibrated = float(min(1.0, max(0.0, raw_score - bias_offset)))
        return JudgeScoreResult(
            judge_model=judge_model,
            raw_score=round(raw_score, 4),
            calibrated_score=round(calibrated, 4),
            passed=bool(data.get("passed", calibrated >= 0.7)),
            criteria_scores={
                str(k): float(v) for k, v in (data.get("criteria_scores") or {}).items()
            },
            rationale=str(data.get("rationale", "")),
        )


class HybridScorer:
    """Combines deterministic validators with calibrated LLM-as-a-Judge scoring."""

    def __init__(
        self,
        deterministic_evaluator: DeterministicEvaluator,
        llm_judge: LLMJudge,
    ) -> None:
        self.deterministic_evaluator = deterministic_evaluator
        self.llm_judge = llm_judge

    async def evaluate(
        self,
        task: EvaluationTaskSpec,
        config: AgentConfig,
        output: str,
        tool_calls: list[str],
        bias_offset: float = 0.0,
        seed: int = 42,
    ) -> HybridEvaluationResult:
        det_score, det_passed, val_results = await asyncio.to_thread(
            self.deterministic_evaluator.evaluate,
            task.validators,
            output,
            tool_calls,
        )

        judge_res: JudgeScoreResult | None = None
        if config.enable_judge:
            judge_res = await self.llm_judge.grade(
                judge_model=config.judge_model,
                prompt=task.prompt,
                reference_answer=task.reference_answer,
                agent_output=output,
                rubric=task.judge_rubric,
                deterministic_score=det_score,
                bias_offset=bias_offset,
                seed=seed,
            )
            w_det = config.deterministic_weight
            w_judge = config.judge_weight
            denom = (w_det + w_judge) or 1.0
            final_score = round(
                (w_det * det_score + w_judge * judge_res.calibrated_score) / denom, 4
            )
            passed = final_score >= config.pass_threshold and (
                det_score > 0.0 if task.validators else True
            )
        else:
            final_score = det_score
            passed = det_passed

        return HybridEvaluationResult(
            deterministic_score=det_score,
            deterministic_passed=det_passed,
            validator_results=val_results,
            judge_result=judge_res,
            final_score=final_score,
            passed=passed,
        )
