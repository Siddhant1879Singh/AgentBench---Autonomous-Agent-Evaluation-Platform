"""Unified multi-provider LLM client via LiteLLM with rate limiting and simulation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import litellm

from agentbench.cache.redis_store import RedisStore
from agentbench.config import PROVIDER_REGISTRY, ProviderSpec, resolve_provider


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMCompletionResult:
    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    provider: str = ""
    model: str = ""


class LiteLLMClient:
    """Multi-provider client supporting OpenAI, Anthropic, Google Gemini, and Groq."""

    def __init__(
        self,
        redis_store: RedisStore | None = None,
        offline_simulation: bool = False,
    ) -> None:
        self.redis_store = redis_store
        self.offline_simulation = offline_simulation
        litellm.drop_params = True

    def validate_provider_credentials(self, model: str) -> ProviderSpec:
        spec = resolve_provider(model)
        if not self.offline_simulation and not os.environ.get(spec.env_key):
            raise RuntimeError(
                f"Missing API key env var '{spec.env_key}' for provider '{spec.name}'. "
                "Set the key or enable AGENTBENCH_OFFLINE_SIMULATION=true."
            )
        return spec

    async def complete(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        seed: int = 42,
        simulation_context: dict[str, Any] | None = None,
    ) -> LLMCompletionResult:
        spec = resolve_provider(model)

        if self.redis_store is not None:
            for _ in range(5):
                allowed = await self.redis_store.acquire_rate_limit(
                    spec.name, spec.rate_limit_rpm
                )
                if allowed:
                    break
                await asyncio.sleep(0.05)

        if self.offline_simulation or not os.environ.get(spec.env_key):
            return self._simulate_response(
                spec=spec,
                model=model,
                messages=messages,
                tools=tools,
                seed=seed,
                sim_ctx=simulation_context or {},
            )

        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if tools and spec.supports_tool_calling:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await litellm.acompletion(**kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        choice = response.choices[0]
        msg = choice.message
        raw_tool_calls = getattr(msg, "tool_calls", None) or []
        parsed_calls: list[ToolCallRequest] = []
        for tc in raw_tool_calls:
            args = tc.function.arguments
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            parsed_calls.append(
                ToolCallRequest(
                    id=getattr(tc, "id", f"call_{len(parsed_calls)}"),
                    name=tc.function.name,
                    arguments=args or {},
                )
            )

        usage = getattr(response, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = (
            (p_tok / 1000.0) * spec.cost_per_1k_input_usd
            + (c_tok / 1000.0) * spec.cost_per_1k_output_usd
        )
        return LLMCompletionResult(
            content=msg.content or "",
            tool_calls=parsed_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=round(cost, 6),
            latency_ms=round(elapsed_ms, 2),
            provider=spec.name,
            model=model,
        )

    def _simulate_response(
        self,
        spec: ProviderSpec,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        seed: int,
        sim_ctx: dict[str, Any],
    ) -> LLMCompletionResult:
        """Deterministic simulator for multi-provider benchmarking without external API keys."""
        user_prompt = next(
            (m.get("content", "") for m in messages if m.get("role") == "user"), ""
        )
        tool_messages = [m for m in messages if m.get("role") == "tool"]

        # Deterministic hash-based quality profile per provider/model/task/seed
        profile_key = f"{model}:{user_prompt}:{seed}"
        digest = int(hashlib.sha256(profile_key.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(digest)

        # Check if this is an LLM-as-a-Judge grading prompt
        if sim_ctx.get("is_judge"):
            return self._simulate_judge_response(spec, model, user_prompt, rng)

        # Allow explicit quality override in tests (e.g. baseline vs degraded candidate)
        pass_prob = float(sim_ctx.get("pass_probability", self._default_pass_prob(model)))
        should_succeed = rng.random() < pass_prob

        # Multi-step tool-use handling before producing final answer
        tool_names = {
            t["function"]["name"] for t in (tools or []) if "function" in t
        }
        already_called = {
            m.get("name") for m in tool_messages if m.get("name")
        }

        if not tool_messages and "kv_lookup" in tool_names and "SKU-" in user_prompt:
            match = re.search(r"(SKU-\d+)", user_prompt)
            sku = match.group(1) if match else "SKU-1000"
            return self._make_sim_result(
                spec,
                model,
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_kv_1", name="kv_lookup", arguments={"key": sku}
                    )
                ],
                rng=rng,
            )

        if "kv_lookup" in already_called and "calculator" not in already_called and "calculator" in tool_names:
            kv_payload = json.loads(tool_messages[-1]["content"])
            qty_match = re.search(r"quantity\s+(\d+)", user_prompt)
            qty = int(qty_match.group(1)) if qty_match else 1
            expr = f"{kv_payload['unit_price']} * {qty} * (1 - {kv_payload['discount_pct']} / 100.0)"
            return self._make_sim_result(
                spec,
                model,
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_calc_1",
                        name="calculator",
                        arguments={"expression": expr},
                    )
                ],
                rng=rng,
            )

        if not tool_messages and "calculator" in tool_names and "compute `" in user_prompt:
            expr_match = re.search(r"compute `([^`]+)`", user_prompt)
            if expr_match:
                return self._make_sim_result(
                    spec,
                    model,
                    content="",
                    tool_calls=[
                        ToolCallRequest(
                            id="call_calc_only",
                            name="calculator",
                            arguments={"expression": expr_match.group(1)},
                        )
                    ],
                    rng=rng,
                )

        if not tool_messages and "sql_query" in tool_names and "sql_query" in user_prompt:
            dept_match = re.search(r"department `([^`]+)`", user_prompt)
            dept = dept_match.group(1) if dept_match else "eng"
            return self._make_sim_result(
                spec,
                model,
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_sql_1",
                        name="sql_query",
                        arguments={
                            "query": f"SELECT SUM(amount) AS total FROM budgets WHERE dept = '{dept}'"
                        },
                    )
                ],
                rng=rng,
            )

        if not tool_messages and "http_mock" in tool_names and "/metrics/" in user_prompt:
            ep_match = re.search(r"(/metrics/[^\s`]+)", user_prompt)
            ep = ep_match.group(1) if ep_match else "/metrics/svc-10"
            return self._make_sim_result(
                spec,
                model,
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_http_1",
                        name="http_mock",
                        arguments={"endpoint": ep},
                    )
                ],
                rng=rng,
            )

        # Final answer synthesis
        ref = sim_ctx.get("reference_answer", "")
        if should_succeed and ref:
            if "Use the `calculator` tool" in user_prompt and tool_messages:
                ans = str(tool_messages[-1]["content"])
            elif "kv_lookup" in already_called and tool_messages:
                val = float(tool_messages[-1]["content"])
                ans = f"{val:.2f}"
            elif "sql_query" in already_called and tool_messages:
                rows = json.loads(tool_messages[-1]["content"])
                ans = str(rows[0][0]) if rows and rows[0] else ref
            elif "http_mock" in already_called and tool_messages:
                data = json.loads(tool_messages[-1]["content"])
                ans = str(data.get("p99_ms", ref))
            else:
                ans = ref
        else:
            ans = self._corrupt_answer(ref, rng)

        return self._make_sim_result(spec, model, content=ans, tool_calls=[], rng=rng)

    def _simulate_judge_response(
        self, spec: ProviderSpec, model: str, user_prompt: str, rng: random.Random
    ) -> LLMCompletionResult:
        """Simulate structured JSON judge scoring grounded in deterministic signals."""
        det_match = re.search(r"DETERMINISTIC_SCORE:\s*([0-9.]+)", user_prompt)
        det_score = float(det_match.group(1)) if det_match else 0.5
        ref_match = re.search(r"REFERENCE_ANSWER:\s*(.*)", user_prompt)
        out_match = re.search(r"AGENT_OUTPUT:\s*(.*)", user_prompt)
        ref_txt = ref_match.group(1).strip() if ref_match else ""
        out_txt = out_match.group(1).strip() if out_match else ""

        overlap = 1.0 if ref_txt and ref_txt == out_txt else det_score
        raw_score = round(min(1.0, max(0.0, 0.7 * det_score + 0.3 * overlap + rng.uniform(-0.05, 0.05))), 3)
        payload = {
            "criteria_scores": {
                "correctness": raw_score,
                "completeness": round(min(1.0, raw_score + 0.03), 3),
                "format_adherence": round(det_score, 3),
            },
            "score": raw_score,
            "passed": raw_score >= 0.7,
            "rationale": f"Evaluated output against rubric with deterministic score {det_score:.2f}.",
        }
        return self._make_sim_result(spec, model, content=json.dumps(payload), tool_calls=[], rng=rng)

    @staticmethod
    def _default_pass_prob(model: str) -> float:
        m = model.lower()
        if "4o-mini" in m or "haiku" in m or "8b" in m:
            return 0.84
        if "flash" in m:
            return 0.86
        if "sonnet" in m or "gpt-4o" in m or "gpt-4.1" in m or "2.5-pro" in m or "70b" in m:
            return 0.92
        return 0.85

    @staticmethod
    def _corrupt_answer(ref: str, rng: random.Random) -> str:
        if not ref:
            return "Unable to determine answer."
        if ref.strip().startswith("{"):
            return '{"error": "malformed_extraction"}'
        if "def solve" in ref:
            return "def solve(*args, **kwargs):\n    return None"
        if ref.isdigit():
            return str(int(ref) + rng.randint(1, 7))
        return f"incorrect_{rng.randint(10, 99)}"

    @staticmethod
    def _make_sim_result(
        spec: ProviderSpec,
        model: str,
        content: str,
        tool_calls: list[ToolCallRequest],
        rng: random.Random,
    ) -> LLMCompletionResult:
        p_tok = rng.randint(140, 380)
        c_tok = rng.randint(35, 160)
        cost = (
            (p_tok / 1000.0) * spec.cost_per_1k_input_usd
            + (c_tok / 1000.0) * spec.cost_per_1k_output_usd
        )
        base_lat = {"groq": 45.0, "google": 75.0, "openai": 95.0, "anthropic": 110.0}.get(
            spec.name, 90.0
        )
        return LLMCompletionResult(
            content=content,
            tool_calls=tool_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=round(cost, 6),
            latency_ms=round(base_lat + rng.uniform(5.0, 45.0), 2),
            provider=spec.name,
            model=model,
        )
