<div align="center">

# AgentBench

### Don't just ask whether an AI agent works. Measure how reliably it works—and what changed between versions.

**A reproducible evaluation and regression-testing platform for LLM-powered agents, with task execution, trace capture, hybrid scoring, human calibration, and statistical comparison.**

</div>

---

## The problem

A demo can make an agent look capable. A benchmark reveals where it fails, how often it succeeds, how much it costs, and whether a new model or prompt actually improves performance.

AgentBench turns agent evaluation into an experiment you can repeat and compare.

## Evaluation loop

**Choose tasks → Run agents → Capture traces → Score outcomes → Compare experiments → Detect regressions**

## Benchmark snapshot

| Measure | Current project benchmark |
|---|---:|
| Reproducible tasks | **220** |
| Task categories | **4** |
| LLM provider families | **4** |
| Persisted asynchronous runs | **1,000+** |
| Judge-to-human calibration agreement | **80%+** |

## What it evaluates

| Category | Example workload | Evaluation signal |
|---|---|---|
| **Coding** | Algorithm and data-structure tasks | Sandboxed Python unit tests |
| **Tool use** | Multi-step workflows using calculator, lookup, SQL, HTTP mock, and JSON tools | Tool trajectory and exact output checks |
| **Reasoning** | Arithmetic, combinatorics, progressions, capacity planning | Deterministic answer validation |
| **Data extraction** | Convert telemetry into structured JSON | JSON Schema and field-level accuracy |

Every task has a deterministic seed and content hash to support reproducibility.

## Core features

- **Provider abstraction** — evaluate models from OpenAI, Anthropic, Google, and Groq through LiteLLM
- **Stateful agent execution** — LangGraph reasoning/tool loop with step limits and persisted traces
- **Deterministic scoring** — exact checks, unit tests, schema validation, and task-specific validators
- **LLM-as-a-Judge** — structured grading for dimensions that cannot be fully checked deterministically
- **Human calibration** — tune judge weighting and thresholds against human-labelled examples; report agreement and correlation measures
- **Experiment comparison** — compare model versions and agent configurations across task outcomes, categories, latency, and cost
- **Regression detection** — use paired and unpaired statistical tests where appropriate instead of relying only on aggregate score changes
- **Asynchronous execution** — batch runs, persist results, and track experiments across 1,000+ runs
- **Runtime controls** — Redis caching, distributed job queue, and sliding-window provider rate limiting

## Why hybrid evaluation?

A judge model can sound confident while grading incorrectly. Deterministic checks are stronger for exact outputs, tests, schemas, and tool behavior; a judge can assess more nuanced qualities. AgentBench combines the two and calibrates the judge against human-labelled examples.

**Scores are evidence with limitations—not a universal guarantee of agent quality.** Calibration, task coverage, evaluator bias, and statistical uncertainty all matter.

## Architecture at a glance

| Component | Responsibility |
|---|---|
| FastAPI | API, experiment management, and asynchronous execution |
| LangGraph | Stateful agent task loop and step-level trace |
| LiteLLM | Provider/model abstraction |
| Task registry | Versioned, seeded tasks and validation definitions |
| Scoring layer | Deterministic validators plus structured judge grading |
| Calibration pipeline | Compare judge scores against human labels |
| Regression analysis | Baseline/candidate comparisons and statistical tests |
| PostgreSQL + Redis | Run persistence, queue/cache, rate limiting |

## Quick start

### Docker Compose
```bash
cp .env.example .env
docker compose up --build
```

API documentation: **http://localhost:8000/docs**

### Local development & tests
```bash
pip install -e ".[dev]"
pytest -v
```

## Stack

**API:** Python · FastAPI  
**Agent execution:** LangGraph · LiteLLM  
**Persistence & runtime:** PostgreSQL · Redis · Async jobs  
**Evaluation:** deterministic validators · LLM-as-a-Judge · human calibration  
**Infrastructure:** Docker · Pytest

<details>
<summary><strong>Statistical comparison methods</strong></summary>

Depending on the comparison and data structure, the project uses two-proportion z-tests, Welch's t-test, McNemar's test for paired task flips, category-level deltas, and latency/cost comparisons.

Statistical significance should be interpreted alongside effect size, task coverage, sample dependence, and practical relevance. A benchmark result is only as representative as its task set and evaluation design.

</details>

<details>
<summary><strong>Reproducibility and traceability</strong></summary>

- Tasks use deterministic seeds and SHA-256 content hashes.
- Agent execution records step-level traces.
- Experiments persist outcomes for later comparison.
- Calibration results and regression analysis can be inspected rather than reduced to a single leaderboard number.

</details>

---

**AgentBench makes agent quality measurable, repeatable, and regression-aware—not just impressive in a single demo.**
