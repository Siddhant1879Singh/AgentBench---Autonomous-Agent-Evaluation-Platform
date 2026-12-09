"""Task registry for loading, saving, hashing, and filtering evaluation tasks."""

from __future__ import annotations

import json
from pathlib import Path

from agentbench.schemas import Difficulty, EvaluationTaskSpec, TaskCategory
from agentbench.tasks.generator import generate_benchmark_tasks

DEFAULT_TASKS_PATH = Path(__file__).resolve().parents[3] / "tasks" / "benchmark_tasks.json"


class TaskRegistry:
    """In-memory and file-backed registry of reproducible evaluation tasks."""

    def __init__(self, tasks: list[EvaluationTaskSpec] | None = None) -> None:
        self._tasks: dict[str, EvaluationTaskSpec] = {}
        if tasks:
            for t in tasks:
                self._tasks[t.task_id] = t

    @classmethod
    def load_default(cls, tasks_path: Path | None = None) -> TaskRegistry:
        """Load tasks from JSON on disk or generate and persist the 220-task suite."""
        path = tasks_path or DEFAULT_TASKS_PATH
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            specs = [EvaluationTaskSpec.model_validate(item) for item in raw]
            return cls(specs)

        specs = generate_benchmark_tasks()
        registry = cls(specs)
        registry.save(path)
        return registry

    def save(self, path: Path | None = None) -> Path:
        target = path or DEFAULT_TASKS_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [t.model_dump(mode="json") for t in self._tasks.values()]
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def __len__(self) -> int:
        return len(self._tasks)

    def get(self, task_id: str) -> EvaluationTaskSpec:
        if task_id not in self._tasks:
            raise KeyError(f"Task '{task_id}' not found")
        return self._tasks[task_id]

    def all(self) -> list[EvaluationTaskSpec]:
        return list(self._tasks.values())

    def filter(
        self,
        task_ids: list[str] | None = None,
        categories: list[TaskCategory] | None = None,
        difficulty: Difficulty | None = None,
        limit: int | None = None,
    ) -> list[EvaluationTaskSpec]:
        items = list(self._tasks.values())
        if task_ids is not None:
            id_set = set(task_ids)
            items = [t for t in items if t.task_id in id_set]
        if categories is not None:
            cat_set = set(categories)
            items = [t for t in items if t.category in cat_set]
        if difficulty is not None:
            items = [t for t in items if t.difficulty == difficulty]
        if limit is not None:
            items = items[:limit]
        return items

    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self._tasks.values():
            counts[t.category.value] = counts.get(t.category.value, 0) + 1
        return counts
