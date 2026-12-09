"""Deterministic generator producing 220 distinct, reproducible evaluation tasks."""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any

from agentbench.schemas import (
    Difficulty,
    EvaluationTaskSpec,
    TaskCategory,
    ValidatorSpec,
    ValidatorType,
)


def compute_task_hash(task_dict: dict[str, Any]) -> str:
    """Compute stable SHA-256 hash excluding content_hash field itself."""
    clean = {k: v for k, v in task_dict.items() if k != "content_hash"}
    encoded = json.dumps(clean, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _finalize_task(task: EvaluationTaskSpec) -> EvaluationTaskSpec:
    task.content_hash = compute_task_hash(task.model_dump(mode="json"))
    return task


def _build_coding_tasks(count: int = 55) -> list[EvaluationTaskSpec]:
    """Generate 55 coding tasks with executable Python unit-test suites."""
    templates = [
        (
            "longest_unique_substring",
            "Longest Substring Without Repeating Characters",
            Difficulty.MEDIUM,
            "Write a Python function `solve(s: str) -> int` that returns the length of the longest substring without repeating characters.",
            "def solve(s: str) -> int:\n    seen = {}\n    left = best = 0\n    for i, ch in enumerate(s):\n        if ch in seen and seen[ch] >= left:\n            left = seen[ch] + 1\n        seen[ch] = i\n        best = max(best, i - left + 1)\n    return best",
            "assert solve('abcabcbb') == 3\nassert solve('bbbbb') == 1\nassert solve('pwwkew') == 3\nassert solve('') == 0",
        ),
        (
            "two_sum_indices",
            "Two Sum Sorted Pair",
            Difficulty.EASY,
            "Write a Python function `solve(nums: list[int], target: int) -> list[int]` returning the 0-based indices `[i, j]` (`i < j`) of two numbers adding up to `target`.",
            "def solve(nums: list[int], target: int) -> list[int]:\n    seen = {}\n    for i, n in enumerate(nums):\n        if target - n in seen:\n            return [seen[target - n], i]\n        seen[n] = i\n    return []",
            "assert solve([2, 7, 11, 15], 9) == [0, 1]\nassert solve([3, 2, 4], 6) == [1, 2]\nassert solve([3, 3], 6) == [0, 1]",
        ),
        (
            "merge_intervals",
            "Merge Overlapping Intervals",
            Difficulty.MEDIUM,
            "Write a Python function `solve(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping `[start, end]` intervals sorted by start.",
            "def solve(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: x[0])\n    merged = [intervals[0][:]]\n    for s, e in intervals[1:]:\n        if s <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], e)\n        else:\n            merged.append([s, e])\n    return merged",
            "assert solve([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert solve([[1,4],[4,5]]) == [[1,5]]\nassert solve([]) == []",
        ),
        (
            "valid_parentheses",
            "Balanced Brackets Validator",
            Difficulty.EASY,
            "Write a Python function `solve(s: str) -> bool` returning True iff brackets `()[]{}` are properly balanced.",
            "def solve(s: str) -> bool:\n    pairs = {')':'(', ']':'[', '}':'{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack",
            "assert solve('()[]{}') is True\nassert solve('([{}])') is True\nassert solve('(]') is False\nassert solve('([)]') is False",
        ),
        (
            "coin_change_min",
            "Minimum Coin Change",
            Difficulty.HARD,
            "Write a Python function `solve(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or -1 if impossible.",
            "def solve(coins: list[int], amount: int) -> int:\n    dp = [amount + 1] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in coins:\n            if c <= a:\n                dp[a] = min(dp[a], dp[a - c] + 1)\n    return dp[amount] if dp[amount] <= amount else -1",
            "assert solve([1, 2, 5], 11) == 3\nassert solve([2], 3) == -1\nassert solve([1], 0) == 0",
        ),
        (
            "top_k_frequent",
            "Top K Frequent Elements",
            Difficulty.MEDIUM,
            "Write a Python function `solve(nums: list[int], k: int) -> list[int]` returning the `k` most frequent integers sorted descending by frequency then ascending by value.",
            "from collections import Counter\ndef solve(nums: list[int], k: int) -> list[int]:\n    cnt = Counter(nums)\n    return [x for x, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]",
            "assert solve([1,1,1,2,2,3], 2) == [1, 2]\nassert solve([4,4,2,2,1], 2) == [2, 4]",
        ),
        (
            "lru_cache_ops",
            "LRU Cache Simulation",
            Difficulty.HARD,
            "Write a Python function `solve(capacity: int, ops: list[tuple]) -> list[int]` simulating an LRU cache where ops are `('put', k, v)` or `('get', k)` and returning all `get` results.",
            "from collections import OrderedDict\ndef solve(capacity: int, ops: list[tuple]) -> list[int]:\n    cache = OrderedDict()\n    out = []\n    for op in ops:\n        if op[0] == 'get':\n            k = op[1]\n            if k in cache:\n                cache.move_to_end(k)\n                out.append(cache[k])\n            else:\n                out.append(-1)\n        else:\n            _, k, v = op\n            if k in cache:\n                cache.move_to_end(k)\n            cache[k] = v\n            if len(cache) > capacity:\n                cache.popitem(last=False)\n    return out",
            "assert solve(2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('get',3)]) == [1, -1, 3]",
        ),
        (
            "run_length_encode",
            "Run-Length String Compression",
            Difficulty.EASY,
            "Write a Python function `solve(s: str) -> str` that run-length encodes `s` as `<char><count>` segments (e.g., `'aaabbc' -> 'a3b2c1'`).",
            "def solve(s: str) -> str:\n    if not s:\n        return ''\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append(f'{cur}{cnt}')\n            cur, cnt = ch, 1\n    out.append(f'{cur}{cnt}')\n    return ''.join(out)",
            "assert solve('aaabbc') == 'a3b2c1'\nassert solve('') == ''\nassert solve('x') == 'x1'",
        ),
        (
            "dijkstra_shortest_path",
            "Weighted Graph Shortest Path",
            Difficulty.HARD,
            "Write a Python function `solve(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` returning shortest path weight from `src` to `dst` or -1.",
            "import heapq\ndef solve(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int:\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges:\n        adj[u].append((v, w))\n    dist = [10**18] * n\n    dist[src] = 0\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        if u == dst:\n            return d\n        for v, w in adj[u]:\n            if d + w < dist[v]:\n                dist[v] = d + w\n                heapq.heappush(pq, (dist[v], v))\n    return -1 if dist[dst] >= 10**18 else dist[dst]",
            "assert solve(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1)], 0, 3) == 4\nassert solve(3, [(0,1,2)], 0, 2) == -1",
        ),
        (
            "matrix_spiral_order",
            "Matrix Spiral Traversal",
            Difficulty.MEDIUM,
            "Write a Python function `solve(matrix: list[list[int]]) -> list[int]` returning elements in clockwise spiral order.",
            "def solve(matrix: list[list[int]]) -> list[int]:\n    if not matrix or not matrix[0]:\n        return []\n    top, bottom, left, right = 0, len(matrix)-1, 0, len(matrix[0])-1\n    res = []\n    while top <= bottom and left <= right:\n        for c in range(left, right+1): res.append(matrix[top][c])\n        top += 1\n        for r in range(top, bottom+1): res.append(matrix[r][right])\n        right -= 1\n        if top <= bottom:\n            for c in range(right, left-1, -1): res.append(matrix[bottom][c])\n            bottom -= 1\n        if left <= right:\n            for r in range(bottom, top-1, -1): res.append(matrix[r][left])\n            left += 1\n    return res",
            "assert solve([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert solve([[1,2],[3,4]]) == [1,2,4,3]",
        ),
        (
            "binary_search_rotated",
            "Search in Rotated Sorted Array",
            Difficulty.MEDIUM,
            "Write a Python function `solve(nums: list[int], target: int) -> int` returning index of `target` in rotated sorted array or -1.",
            "def solve(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[lo] <= nums[mid]:\n            if nums[lo] <= target < nums[mid]: hi = mid - 1\n            else: lo = mid + 1\n        else:\n            if nums[mid] < target <= nums[hi]: lo = mid + 1\n            else: hi = mid - 1\n    return -1",
            "assert solve([4,5,6,7,0,1,2], 0) == 4\nassert solve([4,5,6,7,0,1,2], 3) == -1",
        ),
    ]

    tasks: list[EvaluationTaskSpec] = []
    for idx in range(count):
        base = templates[idx % len(templates)]
        variant = idx // len(templates) + 1
        slug, title, diff, prompt, ref_code, test_suite = base
        # Add deterministic parametric variant constraints so every single task is distinct
        extra_note = (
            f" Variant #{variant}: Ensure O(n log n) or better time complexity and handle empty/edge inputs cleanly."
        )
        task_id = f"code-{idx + 1:03d}-{slug}-v{variant}"
        tasks.append(
            _finalize_task(
                EvaluationTaskSpec(
                    task_id=task_id,
                    title=f"{title} (v{variant})",
                    category=TaskCategory.CODING,
                    difficulty=diff,
                    prompt=f"{prompt}\n{extra_note}\nReturn valid Python code defining `solve`.",
                    available_tools=["python_exec"],
                    validators=[
                        ValidatorSpec(
                            type=ValidatorType.PYTHON_UNIT_TEST,
                            config={"test_code": test_suite, "entrypoint": "solve"},
                            weight=1.0,
                        )
                    ],
                    judge_rubric="Code must define `solve`, pass all unit tests, avoid side effects, and use clean Python 3.11.",
                    reference_answer=ref_code,
                    seed=1000 + idx,
                    tags=["coding", slug, f"variant-{variant}"],
                )
            )
        )
    return tasks


def _build_tool_use_tasks(count: int = 55) -> list[EvaluationTaskSpec]:
    """Generate 55 multi-step tool-use tasks across calculator, kv_lookup, sql_query, and json_parse."""
    rng = random.Random(2026)
    tasks: list[EvaluationTaskSpec] = []

    for idx in range(count):
        mode = idx % 4
        if mode == 0:
            # Calculator + multi-step arithmetic
            a = rng.randint(120, 980)
            b = rng.randint(15, 75)
            c = rng.randint(3, 19)
            ans = (a * b) + (c ** 2)
            tasks.append(
                _finalize_task(
                    EvaluationTaskSpec(
                        task_id=f"tool-{idx + 1:03d}-calc",
                        title=f"Multi-Step Calculator Computation #{idx + 1}",
                        category=TaskCategory.TOOL_USE,
                        difficulty=Difficulty.EASY,
                        prompt=(
                            f"Use the `calculator` tool to compute `({a} * {b}) + ({c} ** 2)`. "
                            f"Return ONLY the final integer result."
                        ),
                        available_tools=["calculator"],
                        validators=[
                            ValidatorSpec(
                                type=ValidatorType.TOOL_TRAJECTORY,
                                config={"required_tools": ["calculator"]},
                                weight=0.4,
                            ),
                            ValidatorSpec(
                                type=ValidatorType.EXACT_MATCH,
                                config={"expected": str(ans), "strip": True},
                                weight=0.6,
                            ),
                        ],
                        judge_rubric="Agent must invoke `calculator` and output the exact integer.",
                        reference_answer=str(ans),
                        seed=2000 + idx,
                        tags=["tool_use", "calculator"],
                    )
                )
            )
        elif mode == 1:
            # KV store lookup + price calculation
            sku = f"SKU-{1000 + idx}"
            unit_price = rng.randint(12, 95)
            qty = rng.randint(2, 9)
            discount_pct = rng.choice([5, 10, 15, 20])
            total = round(unit_price * qty * (1 - discount_pct / 100.0), 2)
            expected_str = f"{total:.2f}"
            expected_escaped = expected_str.replace(".", r"\.")
            tasks.append(
                _finalize_task(
                    EvaluationTaskSpec(
                        task_id=f"tool-{idx + 1:03d}-kv-calc",
                        title=f"Catalog Lookup & Discount Pricing #{idx + 1}",
                        category=TaskCategory.TOOL_USE,
                        difficulty=Difficulty.MEDIUM,
                        prompt=(
                            f"Look up `{sku}` using `kv_lookup` to get its unit price and discount rate, "
                            f"then use `calculator` to compute the discounted total for quantity {qty} "
                            f"formatted to 2 decimal places."
                        ),
                        available_tools=["kv_lookup", "calculator"],
                        tool_context={
                            "kv_store": {
                                sku: {
                                    "sku": sku,
                                    "unit_price": unit_price,
                                    "discount_pct": discount_pct,
                                    "currency": "USD",
                                }
                            }
                        },
                        validators=[
                            ValidatorSpec(
                                type=ValidatorType.TOOL_TRAJECTORY,
                                config={"required_tools": ["kv_lookup", "calculator"]},
                                weight=0.4,
                            ),
                            ValidatorSpec(
                                type=ValidatorType.REGEX,
                                config={"pattern": rf"\b{expected_escaped}\b"},
                                weight=0.6,
                            ),
                        ],
                        judge_rubric="Agent must look up the SKU first and accurately compute the 2-decimal total.",
                        reference_answer=expected_str,
                        seed=2000 + idx,
                        tags=["tool_use", "kv_lookup", "calculator"],
                    )
                )
            )
        elif mode == 2:
            # SQL query over in-memory SQLite table
            dept = rng.choice(["eng", "sales", "ops", "ml"])
            rows = [
                ("alice", "eng", rng.randint(90, 180)),
                ("bob", "sales", rng.randint(80, 160)),
                ("carol", "ml", rng.randint(110, 210)),
                ("dave", "ops", rng.randint(70, 140)),
                ("eve", dept, rng.randint(100, 190)),
            ]
            expected_sum = sum(r[2] for r in rows if r[1] == dept)
            tasks.append(
                _finalize_task(
                    EvaluationTaskSpec(
                        task_id=f"tool-{idx + 1:03d}-sql",
                        title=f"SQL Aggregation Query ({dept}) #{idx + 1}",
                        category=TaskCategory.TOOL_USE,
                        difficulty=Difficulty.MEDIUM,
                        prompt=(
                            f"Use the `sql_query` tool on table `budgets(owner, dept, amount)` to find the "
                            f"total budget `amount` for department `{dept}`. Return ONLY the integer sum."
                        ),
                        available_tools=["sql_query"],
                        tool_context={
                            "sql_tables": {
                                "budgets": {
                                    "columns": ["owner", "dept", "amount"],
                                    "rows": [list(r) for r in rows],
                                }
                            }
                        },
                        validators=[
                            ValidatorSpec(
                                type=ValidatorType.TOOL_TRAJECTORY,
                                config={"required_tools": ["sql_query"]},
                                weight=0.4,
                            ),
                            ValidatorSpec(
                                type=ValidatorType.REGEX,
                                config={"pattern": rf"\b{expected_sum}\b"},
                                weight=0.6,
                            ),
                        ],
                        judge_rubric="Agent must query the SQLite table via sql_query and output the exact integer total.",
                        reference_answer=str(expected_sum),
                        seed=2000 + idx,
                        tags=["tool_use", "sql_query"],
                    )
                )
            )
        else:
            # Mock HTTP API + JSON parse
            service_id = f"svc-{idx + 10}"
            latency = rng.randint(18, 240)
            error_rate = round(rng.uniform(0.01, 0.15), 3)
            tasks.append(
                _finalize_task(
                    EvaluationTaskSpec(
                        task_id=f"tool-{idx + 1:03d}-http",
                        title=f"Telemetry Endpoint Inspection ({service_id}) #{idx + 1}",
                        category=TaskCategory.TOOL_USE,
                        difficulty=Difficulty.HARD,
                        prompt=(
                            f"Call `http_mock` for endpoint `/metrics/{service_id}` and inspect the returned JSON. "
                            f"Report the `p99_ms` integer value only."
                        ),
                        available_tools=["http_mock", "json_parse"],
                        tool_context={
                            "http_endpoints": {
                                f"/metrics/{service_id}": {
                                    "service": service_id,
                                    "status": "degraded" if error_rate > 0.08 else "healthy",
                                    "p99_ms": latency,
                                    "error_rate": error_rate,
                                }
                            }
                        },
                        validators=[
                            ValidatorSpec(
                                type=ValidatorType.TOOL_TRAJECTORY,
                                config={"required_tools": ["http_mock"]},
                                weight=0.4,
                            ),
                            ValidatorSpec(
                                type=ValidatorType.EXACT_MATCH,
                                config={"expected": str(latency), "strip": True},
                                weight=0.6,
                            ),
                        ],
                        judge_rubric="Agent must fetch the endpoint and extract p99_ms accurately.",
                        reference_answer=str(latency),
                        seed=2000 + idx,
                        tags=["tool_use", "http_mock"],
                    )
                )
            )

    return tasks


def _build_reasoning_tasks(count: int = 55) -> list[EvaluationTaskSpec]:
    """Generate 55 quantitative, combinatorics, modular arithmetic, and logic tasks."""
    rng = random.Random(3037)
    tasks: list[EvaluationTaskSpec] = []

    for idx in range(count):
        kind = idx % 4
        if kind == 0:
            # Modular exponentiation
            base = rng.randint(3, 19)
            exp = rng.randint(5, 14)
            mod = rng.choice([7, 11, 13, 17, 19, 23])
            ans = pow(base, exp, mod)
            prompt = f"Compute `({base}^{exp}) mod {mod}`. Return ONLY the integer remainder."
            diff = Difficulty.MEDIUM
        elif kind == 1:
            # Combinatorics: n choose k
            n = rng.randint(6, 14)
            k = rng.randint(2, min(5, n - 1))
            ans = math.comb(n, k)
            prompt = (
                f"A team of {k} engineers is selected from {n} candidates. "
                f"How many distinct teams can be formed? Return ONLY the integer count."
            )
            diff = Difficulty.EASY
        elif kind == 2:
            # Arithmetic series sum
            start = rng.randint(2, 15)
            step = rng.randint(3, 9)
            terms = rng.randint(10, 25)
            ans = terms * (2 * start + (terms - 1) * step) // 2
            prompt = (
                f"Find the sum of the first {terms} terms of the arithmetic progression starting at {start} "
                f"with common difference {step}. Return ONLY the integer sum."
            )
            diff = Difficulty.MEDIUM
        else:
            # System capacity / scheduling constraint
            workers = rng.randint(4, 12)
            tasks_per_worker_hr = rng.randint(15, 35)
            hours = rng.randint(3, 8)
            overhead_pct = rng.choice([10, 20])
            raw_capacity = workers * tasks_per_worker_hr * hours
            ans = int(raw_capacity * (100 - overhead_pct) // 100)
            prompt = (
                f"A cluster has {workers} workers, each processing {tasks_per_worker_hr} jobs/hour. "
                f"Over {hours} hours with {overhead_pct}% coordination overhead, how many net jobs complete? "
                f"Return ONLY the integer."
            )
            diff = Difficulty.HARD

        tasks.append(
            _finalize_task(
                EvaluationTaskSpec(
                    task_id=f"reason-{idx + 1:03d}",
                    title=f"Quantitative Reasoning Task #{idx + 1}",
                    category=TaskCategory.REASONING,
                    difficulty=diff,
                    prompt=prompt,
                    available_tools=["calculator"],
                    validators=[
                        ValidatorSpec(
                            type=ValidatorType.REGEX,
                            config={"pattern": rf"(?<!\d){ans}(?!\d)"},
                            weight=1.0,
                        )
                    ],
                    judge_rubric="Answer must match the mathematically exact integer value without ambiguity.",
                    reference_answer=str(ans),
                    seed=3000 + idx,
                    tags=["reasoning", f"kind-{kind}"],
                )
            )
        )
    return tasks


def _build_data_extraction_tasks(count: int = 55) -> list[EvaluationTaskSpec]:
    """Generate 55 structured JSON extraction tasks validated via JSON Schema + field checks."""
    rng = random.Random(4049)
    tasks: list[EvaluationTaskSpec] = []

    schema = {
        "type": "object",
        "required": ["incident_id", "service", "severity", "latency_ms", "resolved"],
        "properties": {
            "incident_id": {"type": "string"},
            "service": {"type": "string"},
            "severity": {"type": "string", "enum": ["SEV1", "SEV2", "SEV3"]},
            "latency_ms": {"type": "integer"},
            "resolved": {"type": "boolean"},
        },
        "additionalProperties": False,
    }

    services = ["auth-gateway", "billing-worker", "vector-indexer", "judge-router", "redis-proxy"]
    severities = ["SEV1", "SEV2", "SEV3"]

    for idx in range(count):
        inc_id = f"INC-{5000 + idx}"
        svc = services[idx % len(services)]
        sev = severities[idx % len(severities)]
        lat = rng.randint(110, 4800)
        resolved = bool(idx % 2 == 0)
        status_text = "mitigated and closed" if resolved else "still investigating"

        raw_log = (
            f"[2026-11-{(idx % 28) + 1:02d}T14:22:09Z] ALERT {inc_id}: Service '{svc}' experienced "
            f"p99 spike to {lat}ms under {sev} classification. Current state: {status_text}."
        )
        expected_obj = {
            "incident_id": inc_id,
            "service": svc,
            "severity": sev,
            "latency_ms": lat,
            "resolved": resolved,
        }
        tasks.append(
            _finalize_task(
                EvaluationTaskSpec(
                    task_id=f"extract-{idx + 1:03d}",
                    title=f"Incident Log Extraction ({inc_id})",
                    category=TaskCategory.DATA_EXTRACTION,
                    difficulty=Difficulty.EASY if idx % 3 == 0 else Difficulty.MEDIUM,
                    prompt=(
                        "Extract structured incident telemetry from the log below as strict JSON with keys "
                        "`incident_id`, `service`, `severity` (SEV1/SEV2/SEV3), `latency_ms` (int), and "
                        "`resolved` (bool). Output ONLY valid JSON.\n\n"
                        f"LOG: {raw_log}"
                    ),
                    available_tools=["json_parse"],
                    validators=[
                        ValidatorSpec(
                            type=ValidatorType.JSON_SCHEMA,
                            config={"schema": schema, "expected_values": expected_obj},
                            weight=1.0,
                        )
                    ],
                    judge_rubric="Output must be strict JSON conforming to schema and matching every extracted field.",
                    reference_answer=json.dumps(expected_obj),
                    seed=4000 + idx,
                    tags=["data_extraction", "json_schema"],
                )
            )
        )
    return tasks


def generate_benchmark_tasks() -> list[EvaluationTaskSpec]:
    """Generate the full 220-task reproducible benchmark suite across 4 categories."""
    tasks: list[EvaluationTaskSpec] = []
    tasks.extend(_build_coding_tasks(55))
    tasks.extend(_build_tool_use_tasks(55))
    tasks.extend(_build_reasoning_tasks(55))
    tasks.extend(_build_data_extraction_tasks(55))
    return tasks
