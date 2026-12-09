"""Safe, task-scoped tool runtime for autonomous agent execution."""

from __future__ import annotations

import ast
import json
import operator
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError(f"Unsupported expression AST node: {type(node).__name__}")


TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "calculator": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '(12 * 5) + 3'"}
                },
                "required": ["expression"],
            },
        },
    },
    "kv_lookup": {
        "type": "function",
        "function": {
            "name": "kv_lookup",
            "description": "Look up a record by key from the task key-value catalog.",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        },
    },
    "sql_query": {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Execute a read-only SQL SELECT query against task SQLite tables.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    "http_mock": {
        "type": "function",
        "function": {
            "name": "http_mock",
            "description": "Fetch JSON telemetry from a mocked internal HTTP endpoint.",
            "parameters": {
                "type": "object",
                "properties": {"endpoint": {"type": "string"}},
                "required": ["endpoint"],
            },
        },
    },
    "json_parse": {
        "type": "function",
        "function": {
            "name": "json_parse",
            "description": "Validate and extract a field or formatted JSON from a JSON string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "payload": {"type": "string"},
                    "key": {"type": "string"},
                },
                "required": ["payload"],
            },
        },
    },
    "python_exec": {
        "type": "function",
        "function": {
            "name": "python_exec",
            "description": "Execute a short Python snippet in a sandboxed subprocess.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
}


class ToolRuntime:
    """Executes tool calls inside task-isolated context."""

    def __init__(self, available_tools: list[str], tool_context: dict[str, Any]) -> None:
        self.available_tools = available_tools
        self.tool_context = tool_context

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            TOOL_DEFINITIONS[name]
            for name in self.available_tools
            if name in TOOL_DEFINITIONS
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self.available_tools:
            return json.dumps({"error": f"Tool '{name}' is not enabled for this task"})

        if name == "calculator":
            expr = str(arguments.get("expression", ""))
            tree = ast.parse(expr, mode="eval")
            val = _safe_eval_expr(tree.body)
            return str(val)

        if name == "kv_lookup":
            key = str(arguments.get("key", ""))
            store = self.tool_context.get("kv_store", {})
            return json.dumps(store.get(key, {"error": f"Key '{key}' not found"}))

        if name == "sql_query":
            query = str(arguments.get("query", "")).strip()
            if not query.lower().startswith("select"):
                return json.dumps({"error": "Only SELECT queries are permitted"})
            return self._run_sqlite_query(query)

        if name == "http_mock":
            endpoint = str(arguments.get("endpoint", ""))
            endpoints = self.tool_context.get("http_endpoints", {})
            return json.dumps(endpoints.get(endpoint, {"error": f"404: {endpoint}"}))

        if name == "json_parse":
            payload = str(arguments.get("payload", "{}"))
            data = json.loads(payload)
            key = arguments.get("key")
            return json.dumps(data.get(key) if key else data)

        if name == "python_exec":
            return self._run_python_sandbox(str(arguments.get("code", "")))

        return json.dumps({"error": f"Unknown tool '{name}'"})

    def _run_sqlite_query(self, query: str) -> str:
        conn = sqlite3.connect(":memory:")
        try:
            tables = self.tool_context.get("sql_tables", {})
            for tbl_name, spec in tables.items():
                cols = spec["columns"]
                col_defs = ", ".join(f'"{c}"' for c in cols)
                conn.execute(f'CREATE TABLE "{tbl_name}" ({col_defs})')
                placeholders = ", ".join("?" for _ in cols)
                conn.executemany(
                    f'INSERT INTO "{tbl_name}" VALUES ({placeholders})', spec["rows"]
                )
            rows = conn.execute(query).fetchall()
            return json.dumps(rows)
        finally:
            conn.close()

    @staticmethod
    def _run_python_sandbox(code: str, timeout_s: int = 5) -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / "snippet.py"
            script.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
            )
            return json.dumps(
                {
                    "returncode": proc.returncode,
                    "stdout": proc.stdout[:4000],
                    "stderr": proc.stderr[:2000],
                }
            )
