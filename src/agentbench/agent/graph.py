"""LangGraph stateful autonomous agent loop with full trajectory capture."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agentbench.agent.tools import ToolRuntime
from agentbench.providers.litellm_client import LiteLLMClient, ToolCallRequest
from agentbench.schemas import AgentConfig, EvaluationTaskSpec, StepTraceSchema


class AgentGraphState(TypedDict):
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    tool_calls_used: list[str]
    traces: list[dict[str, Any]]
    step_count: int
    max_steps: int
    final_output: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass
class AgentExecutionOutput:
    final_output: str
    tool_calls: list[str]
    traces: list[StepTraceSchema] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class LangGraphAgentRunner:
    """Executes an EvaluationTaskSpec using a LangGraph StateGraph + LiteLLM."""

    def __init__(self, llm_client: LiteLLMClient) -> None:
        self.llm_client = llm_client

    async def run_task(
        self,
        task: EvaluationTaskSpec,
        config: AgentConfig,
        seed: int | None = None,
        simulation_overrides: dict[str, Any] | None = None,
    ) -> AgentExecutionOutput:
        started = time.perf_counter()
        runtime = ToolRuntime(task.available_tools, task.tool_context)
        tool_schemas = runtime.get_tool_schemas()
        active_seed = seed if seed is not None else config.seed
        sim_ctx = {
            "reference_answer": task.reference_answer,
            **(simulation_overrides or {}),
        }

        async def reason_node(state: AgentGraphState) -> dict[str, Any]:
            res = await self.llm_client.complete(
                model=config.model,
                messages=state["messages"],
                tools=tool_schemas or None,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                seed=active_seed,
                simulation_context=sim_ctx,
            )

            next_step = state["step_count"] + 1
            traces = list(state["traces"])
            pending: list[dict[str, Any]] = []
            new_messages = list(state["messages"])

            if res.tool_calls:
                serialized_tcs = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in res.tool_calls
                ]
                new_messages.append(
                    {
                        "role": "assistant",
                        "content": res.content or "",
                        "tool_calls": serialized_tcs,
                    }
                )
                for tc in res.tool_calls:
                    pending.append(
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    )
                traces.append(
                    StepTraceSchema(
                        step_index=len(traces),
                        node_name="reason",
                        action_type="llm_call",
                        content=f"Requested tools: {[tc.name for tc in res.tool_calls]}",
                        latency_ms=res.latency_ms,
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                    ).model_dump()
                )
                final_out = state["final_output"]
            else:
                new_messages.append({"role": "assistant", "content": res.content})
                traces.append(
                    StepTraceSchema(
                        step_index=len(traces),
                        node_name="reason",
                        action_type="final_answer",
                        content=res.content,
                        latency_ms=res.latency_ms,
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                    ).model_dump()
                )
                final_out = res.content

            return {
                "messages": new_messages,
                "pending_tool_calls": pending,
                "traces": traces,
                "step_count": next_step,
                "final_output": final_out,
                "prompt_tokens": state["prompt_tokens"] + res.prompt_tokens,
                "completion_tokens": state["completion_tokens"] + res.completion_tokens,
                "cost_usd": round(state["cost_usd"] + res.cost_usd, 6),
            }

        async def tools_node(state: AgentGraphState) -> dict[str, Any]:
            new_messages = list(state["messages"])
            traces = list(state["traces"])
            used = list(state["tool_calls_used"])

            for tc in state["pending_tool_calls"]:
                t_start = time.perf_counter()
                output = runtime.execute(tc["name"], tc["arguments"])
                t_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                used.append(tc["name"])
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": output,
                    }
                )
                traces.append(
                    StepTraceSchema(
                        step_index=len(traces),
                        node_name="tools",
                        action_type="tool_call",
                        tool_name=tc["name"],
                        tool_input=tc["arguments"],
                        tool_output=output,
                        latency_ms=t_ms,
                    ).model_dump()
                )

            return {
                "messages": new_messages,
                "pending_tool_calls": [],
                "tool_calls_used": used,
                "traces": traces,
            }

        def should_continue(state: AgentGraphState) -> str:
            if state["pending_tool_calls"] and state["step_count"] < state["max_steps"]:
                return "tools"
            return END

        builder = StateGraph(AgentGraphState)
        builder.add_node("reason", reason_node)
        builder.add_node("tools", tools_node)
        builder.add_edge(START, "reason")
        builder.add_conditional_edges("reason", should_continue, {"tools": "tools", END: END})
        builder.add_edge("tools", "reason")
        graph = builder.compile()

        sys_prompt = config.system_prompt_override or task.system_prompt
        initial_state: AgentGraphState = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task.prompt},
            ],
            "pending_tool_calls": [],
            "tool_calls_used": [],
            "traces": [],
            "step_count": 0,
            "max_steps": config.max_steps,
            "final_output": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
        }

        final_state = await graph.ainvoke(initial_state)
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return AgentExecutionOutput(
            final_output=final_state["final_output"],
            tool_calls=final_state["tool_calls_used"],
            traces=[StepTraceSchema.model_validate(t) for t in final_state["traces"]],
            prompt_tokens=final_state["prompt_tokens"],
            completion_tokens=final_state["completion_tokens"],
            cost_usd=final_state["cost_usd"],
            latency_ms=total_ms,
        )
