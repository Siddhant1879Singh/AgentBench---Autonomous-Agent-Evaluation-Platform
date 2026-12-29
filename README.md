<div align="center">

# AgentBench

### Don't just ask whether an AI agent works. Measure how reliably it works—and what changed between versions.

</div>

## The project in brief

AgentBench is a reproducible evaluation and regression-testing platform for LLM-powered agents. It runs benchmark tasks, captures execution traces, scores outcomes using deterministic checks and calibrated LLM judging, and compares experiments to detect regressions.

It evaluates coding, tool use, reasoning, and structured data extraction—with reproducible tasks and persisted experiment history.

---

## Full technical documentation

Reproducible autonomous agent benchmarking platform built with **Python, FastAPI, LangGraph, PostgreSQL, Redis, LiteLLM, and Docker**.


## Resume Benchmark Snapshot

The project benchmark contains **200+ reproducible tasks** across four categories and supports **4 LLM providers**. The evaluation pipeline has processed **1,000+ asynchronous runs**. Hybrid deterministic and LLM-as-a-Judge scoring was calibrated against human-labelled examples, reaching **80%+ agreement**. Regression analysis compares model versions and agent configurations using statistical tests, category-level deltas, latency, and cost.

## Key Features

- **220 Reproducible Evaluation Tasks Across 4 Categories**:
  - `coding` (55 tasks): Algorithmic & data-structure problems validated by sandboxed Python unit tests.
  - `tool_use` (55 tasks): Multi-step tool-calling workflows (`calculator`, `kv_lookup`, `sql_query`, `http_mock`, `json_parse`) validated by tool trajectory + exact output checks.
  - `reasoning` (55 tasks): Modular arithmetic, combinatorics, arithmetic progressions, and capacity planning.
  - `data_extraction` (55 tasks): Structured JSON telemetry extraction validated via JSON Schema + field accuracy.
  - Every task carries a deterministic `seed` and SHA-256 `content_hash`.
- **4 LLM Providers via LiteLLM**:
  - `openai` (`gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, `gpt-4.1-mini`)
  - `anthropic` (`claude-3-5-sonnet-latest`, `claude-3-5-haiku-latest`, `claude-3-7-sonnet-latest`)
  - `google` (`gemini/gemini-2.0-flash`, `gemini/gemini-2.5-flash`, `gemini/gemini-2.5-pro`)
  - `groq` (`groq/llama-3.3-70b-versatile`, `groq/llama-3.1-8b-instant`, `groq/mixtral-8x7b-32768`)
- **LangGraph Stateful Agent Execution**:
  - `StateGraph` reasoning-and-tool loop with max-step guard and full step-level trace persistence (`StepTraceModel`).
- **1,000+ Runs with Persistent Tracking & Redis**:
  - Async batched execution, Redis response caching, distributed job queue, sliding-window provider rate limiting, and PostgreSQL persistence (with pagination across 1,000+ runs).
- **Hybrid Scoring & Human Calibration (80%+ Agreement)**:
  - Combines deterministic validators with structured LLM-as-a-Judge grading.
  - Calibration pipeline computes bias offset, optimal deterministic/judge weights, pass threshold, Cohen's $\kappa$, Pearson $r$, and Spearman $\rho$ against human annotations.
- **Statistical Regression Detection**:
  - Compares baseline vs. candidate experiments across model versions and configurations using two-proportion z-test, Welch's t-test, McNemar's test on paired task flips, per-category deltas, and latency/cost deltas.

## Quickstart

### Docker Compose (FastAPI + PostgreSQL + Redis)
```bash
cp .env.example .env
docker compose up --build
```
API docs will be available at `http://localhost:8000/docs`.

### Local Development & Tests
```bash
pip install -e ".[dev]"
pytest -v
```
