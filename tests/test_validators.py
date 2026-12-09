"""Tests for deterministic validators including sandboxed Python unit test execution."""

from __future__ import annotations

from agentbench.schemas import ValidatorSpec, ValidatorType
from agentbench.scoring.validators import DeterministicEvaluator


def test_exact_and_regex_validators() -> None:
    ev = DeterministicEvaluator()
    score, passed, _ = ev.evaluate(
        [
            ValidatorSpec(type=ValidatorType.EXACT_MATCH, config={"expected": "42"}),
            ValidatorSpec(type=ValidatorType.REGEX, config={"pattern": r"^42$"}),
        ],
        output="  42 \n",
    )
    assert passed is True
    assert score == 1.0


def test_json_schema_validator() -> None:
    ev = DeterministicEvaluator()
    schema = {
        "type": "object",
        "required": ["incident_id", "latency_ms"],
        "properties": {
            "incident_id": {"type": "string"},
            "latency_ms": {"type": "integer"},
        },
    }
    score, passed, _ = ev.evaluate(
        [
            ValidatorSpec(
                type=ValidatorType.JSON_SCHEMA,
                config={
                    "schema": schema,
                    "expected_values": {"incident_id": "INC-1", "latency_ms": 250},
                },
            )
        ],
        output='```json\n{"incident_id": "INC-1", "latency_ms": 250}\n```',
    )
    assert passed is True
    assert score == 1.0

    bad_score, bad_passed, _ = ev.evaluate(
        [ValidatorSpec(type=ValidatorType.JSON_SCHEMA, config={"schema": schema})],
        output="not json",
    )
    assert bad_passed is False
    assert bad_score == 0.0


def test_python_unit_test_validator() -> None:
    ev = DeterministicEvaluator(timeout_seconds=5)
    spec = ValidatorSpec(
        type=ValidatorType.PYTHON_UNIT_TEST,
        config={"test_code": "assert solve(2, 3) == 5\nassert solve(-1, 1) == 0"},
    )
    score, passed, _ = ev.evaluate(
        [spec],
        output="```python\ndef solve(a, b):\n    return a + b\n```",
    )
    assert passed is True
    assert score == 1.0

    bad_score, bad_passed, _ = ev.evaluate(
        [spec],
        output="def solve(a, b):\n    return a - b",
    )
    assert bad_passed is False
    assert bad_score == 0.0


def test_tool_trajectory_validator() -> None:
    ev = DeterministicEvaluator()
    spec = ValidatorSpec(
        type=ValidatorType.TOOL_TRAJECTORY,
        config={"required_tools": ["kv_lookup", "calculator"], "strict_order": True},
    )
    score, passed, _ = ev.evaluate(
        [spec], output="done", tool_calls=["kv_lookup", "calculator"]
    )
    assert passed is True
    assert score == 1.0

    score2, passed2, _ = ev.evaluate(
        [spec], output="done", tool_calls=["calculator", "kv_lookup"]
    )
    assert passed2 is False
    assert score2 < 1.0
