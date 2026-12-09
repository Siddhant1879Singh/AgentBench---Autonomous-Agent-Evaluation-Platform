"""Tests for 4 LLM providers via LiteLLM and LangGraph multi-step agent execution."""

from __future__ import annotations

import pytest

from agentbench.api.deps import AppContainer
from agentbench.config import PROVIDER_REGISTRY
from agentbench.schemas import AgentConfig, TaskCategory


@pytest.mark.asyncio
async def test_four_providers_execute_langgraph_agent(container: AppContainer) -> None:
    assert set(PROVIDER_REGISTRY.keys()) == {"openai", "anthropic", "google", "groq"}

    tool_task = container.task_registry.filter(categories=[TaskCategory.TOOL_USE])[1]
    assert "kv_lookup" in tool_task.available_tools

    for provider_name, spec in PROVIDER_REGISTRY.items():
        cfg = AgentConfig(
            provider=provider_name,
            model=spec.default_model,
            seed=42,
            max_steps=6,
        )
        out = await container.agent_runner.run_task(
            task=tool_task,
            config=cfg,
            simulation_overrides={"pass_probability": 1.0},
        )
        assert out.final_output == tool_task.reference_answer
        assert "kv_lookup" in out.tool_calls
        assert "calculator" in out.tool_calls
        assert len(out.traces) >= 3
        assert out.prompt_tokens > 0
        assert out.completion_tokens > 0
        assert out.cost_usd > 0.0
