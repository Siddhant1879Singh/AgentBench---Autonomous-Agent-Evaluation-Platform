"""Deterministic task validators including sandboxed Python unit test execution."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jsonschema

from agentbench.schemas import ValidatorResult, ValidatorSpec, ValidatorType


def strip_markdown_fences(text: str) -> str:
    """Extract content from ```python ... ``` or ```json ... ``` markdown blocks if present."""
    stripped = text.strip()
    fence_match = re.search(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", stripped, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


class DeterministicEvaluator:
    """Runs all deterministic validators attached to an EvaluationTaskSpec."""

    def __init__(self, timeout_seconds: int = 10) -> None:
        self.timeout_seconds = timeout_seconds

    def evaluate(
        self,
        validators: list[ValidatorSpec],
        output: str,
        tool_calls: list[str] | None = None,
    ) -> tuple[float, bool, list[ValidatorResult]]:
        if not validators:
            return 1.0, True, []

        results: list[ValidatorResult] = []
        total_weight = 0.0
        weighted_score = 0.0

        for spec in validators:
            res = self._run_single(spec, output, tool_calls or [])
            results.append(res)
            total_weight += spec.weight
            weighted_score += res.score * spec.weight

        final_score = round(weighted_score / total_weight, 4) if total_weight > 0 else 0.0
        all_passed = all(r.passed for r in results)
        return final_score, all_passed, results

    def _run_single(
        self, spec: ValidatorSpec, output: str, tool_calls: list[str]
    ) -> ValidatorResult:
        if spec.type == ValidatorType.EXACT_MATCH:
            return self._exact_match(spec.config, output)
        if spec.type == ValidatorType.REGEX:
            return self._regex_match(spec.config, output)
        if spec.type == ValidatorType.JSON_SCHEMA:
            return self._json_schema(spec.config, output)
        if spec.type == ValidatorType.PYTHON_UNIT_TEST:
            return self._python_unit_test(spec.config, output)
        if spec.type == ValidatorType.TOOL_TRAJECTORY:
            return self._tool_trajectory(spec.config, tool_calls)
        return ValidatorResult(
            validator_type=spec.type,
            passed=False,
            score=0.0,
            details=f"Unsupported validator type: {spec.type}",
        )

    @staticmethod
    def _exact_match(cfg: dict[str, Any], output: str) -> ValidatorResult:
        expected = str(cfg.get("expected", ""))
        actual = output.strip() if cfg.get("strip", True) else output
        if cfg.get("case_insensitive", False):
            passed = actual.lower() == expected.lower()
        else:
            passed = actual == expected
        return ValidatorResult(
            validator_type=ValidatorType.EXACT_MATCH,
            passed=passed,
            score=1.0 if passed else 0.0,
            details="Matched expected output" if passed else f"Expected '{expected}', got '{actual[:120]}'",
        )

    @staticmethod
    def _regex_match(cfg: dict[str, Any], output: str) -> ValidatorResult:
        pattern = str(cfg.get("pattern", ""))
        flags = re.IGNORECASE if cfg.get("ignore_case", False) else 0
        target = output.strip() if cfg.get("strip", True) else output
        matched = re.search(pattern, target, flags=flags) is not None
        return ValidatorResult(
            validator_type=ValidatorType.REGEX,
            passed=matched,
            score=1.0 if matched else 0.0,
            details=f"Pattern '{pattern}' {'matched' if matched else 'did not match'}",
        )

    @staticmethod
    def _json_schema(cfg: dict[str, Any], output: str) -> ValidatorResult:
        cleaned = strip_markdown_fences(output)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return ValidatorResult(
                validator_type=ValidatorType.JSON_SCHEMA,
                passed=False,
                score=0.0,
                details=f"Invalid JSON: {exc}",
            )

        schema = cfg.get("schema")
        if schema:
            try:
                jsonschema.validate(instance=parsed, schema=schema)
            except jsonschema.ValidationError as exc:
                return ValidatorResult(
                    validator_type=ValidatorType.JSON_SCHEMA,
                    passed=False,
                    score=0.25,
                    details=f"Schema validation error: {exc.message}",
                )

        expected_values = cfg.get("expected_values")
        if isinstance(expected_values, dict) and isinstance(parsed, dict):
            total_keys = len(expected_values)
            matches = sum(1 for k, v in expected_values.items() if parsed.get(k) == v)
            score = round(matches / total_keys, 4) if total_keys else 1.0
            passed = matches == total_keys
            return ValidatorResult(
                validator_type=ValidatorType.JSON_SCHEMA,
                passed=passed,
                score=score,
                details=f"Matched {matches}/{total_keys} expected fields",
            )

        return ValidatorResult(
            validator_type=ValidatorType.JSON_SCHEMA,
            passed=True,
            score=1.0,
            details="JSON schema valid",
        )

    def _python_unit_test(self, cfg: dict[str, Any], output: str) -> ValidatorResult:
        code = strip_markdown_fences(output)
        test_code = str(cfg.get("test_code", ""))
        harness = f"{code}\n\n# --- Evaluation Tests ---\n{test_code}\nprint('__ALL_TESTS_PASSED__')\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "eval_solution.py"
            test_file.write_text(harness, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(test_file)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    cwd=tmpdir,
                )
            except subprocess.TimeoutExpired:
                return ValidatorResult(
                    validator_type=ValidatorType.PYTHON_UNIT_TEST,
                    passed=False,
                    score=0.0,
                    details=f"Timed out after {self.timeout_seconds}s",
                )

        passed = proc.returncode == 0 and "__ALL_TESTS_PASSED__" in proc.stdout
        return ValidatorResult(
            validator_type=ValidatorType.PYTHON_UNIT_TEST,
            passed=passed,
            score=1.0 if passed else 0.0,
            details="All unit tests passed" if passed else (proc.stderr.strip() or proc.stdout.strip())[:300],
        )

    @staticmethod
    def _tool_trajectory(cfg: dict[str, Any], tool_calls: list[str]) -> ValidatorResult:
        required = list(cfg.get("required_tools", []))
        if not required:
            return ValidatorResult(
                validator_type=ValidatorType.TOOL_TRAJECTORY,
                passed=True,
                score=1.0,
                details="No required tools specified",
            )
        called_set = set(tool_calls)
        hits = sum(1 for t in required if t in called_set)
        score = round(hits / len(required), 4)
        passed = hits == len(required)
        if passed and cfg.get("strict_order", False):
            idx = 0
            for call in tool_calls:
                if idx < len(required) and call == required[idx]:
                    idx += 1
            passed = idx == len(required)
            score = 1.0 if passed else round(idx / len(required), 4)
        return ValidatorResult(
            validator_type=ValidatorType.TOOL_TRAJECTORY,
            passed=passed,
            score=score,
            details=f"Called {hits}/{len(required)} required tools: {tool_calls}",
        )
