"""Tests for the 200+ reproducible evaluation task suite."""

from __future__ import annotations

from pathlib import Path

from agentbench.schemas import TaskCategory
from agentbench.tasks.generator import generate_benchmark_tasks
from agentbench.tasks.registry import TaskRegistry


def test_task_suite_exceeds_200_and_covers_all_categories() -> None:
    tasks = generate_benchmark_tasks()
    assert len(tasks) >= 200
    assert len(tasks) == 220

    ids = [t.task_id for t in tasks]
    assert len(set(ids)) == len(tasks)

    reg = TaskRegistry(tasks)
    counts = reg.category_counts()
    for cat in TaskCategory:
        assert counts[cat.value] == 55


def test_tasks_are_deterministic_with_stable_hashes(tmp_path: Path) -> None:
    tasks_a = generate_benchmark_tasks()
    tasks_b = generate_benchmark_tasks()
    assert [t.content_hash for t in tasks_a] == [t.content_hash for t in tasks_b]
    assert all(len(t.content_hash) == 16 for t in tasks_a)

    out_path = tmp_path / "tasks.json"
    reg = TaskRegistry(tasks_a)
    reg.save(out_path)
    reloaded = TaskRegistry.load_default(out_path)
    assert len(reloaded) == 220
    assert reloaded.get(tasks_a[0].task_id).content_hash == tasks_a[0].content_hash
