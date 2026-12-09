"""Redis store with automatic in-memory fallback for local/test environments."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict, deque
from typing import Any

import redis.asyncio as aioredis


class RedisStore:
    """Unified cache, job queue, rate limiter, and progress store backed by Redis."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", ttl_seconds: int = 3600) -> None:
        self.redis_url = redis_url
        self.ttl_seconds = ttl_seconds
        self._client: aioredis.Redis | None = None
        self._use_memory = False

        # In-memory fallback structures
        self._mem_cache: dict[str, tuple[float, str]] = {}
        self._mem_queues: dict[str, deque[str]] = defaultdict(deque)
        self._mem_progress: dict[str, dict[str, str]] = defaultdict(dict)
        self._mem_rate_windows: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def connect(self) -> bool:
        """Attempt connection to Redis; fall back to in-memory store if unreachable."""
        try:
            client = aioredis.from_url(self.redis_url, decode_responses=True, socket_timeout=1.5)
            await client.ping()
            self._client = client
            self._use_memory = False
            return True
        except Exception:
            self._client = None
            self._use_memory = True
            return False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def is_redis_connected(self) -> bool:
        return self._client is not None and not self._use_memory

    @staticmethod
    def build_cache_key(task_hash: str, config_hash: str, seed: int) -> str:
        raw = f"{task_hash}:{config_hash}:{seed}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"agentbench:run_cache:{digest}"

    async def get_cached_run(self, key: str) -> dict[str, Any] | None:
        if self.is_redis_connected and self._client is not None:
            try:
                val = await self._client.get(key)
                return json.loads(val) if val else None
            except Exception:
                pass
        async with self._lock:
            entry = self._mem_cache.get(key)
            if not entry:
                return None
            expires_at, payload = entry
            if time.time() > expires_at:
                del self._mem_cache[key]
                return None
            return json.loads(payload)

    async def set_cached_run(self, key: str, payload: dict[str, Any]) -> None:
        serialized = json.dumps(payload)
        if self.is_redis_connected and self._client is not None:
            try:
                await self._client.setex(key, self.ttl_seconds, serialized)
                return
            except Exception:
                pass
        async with self._lock:
            self._mem_cache[key] = (time.time() + self.ttl_seconds, serialized)

    # ------------------------------------------------------------------
    # Distributed Job Queue
    # ------------------------------------------------------------------
    async def enqueue_jobs(self, queue_name: str, jobs: list[dict[str, Any]]) -> int:
        if not jobs:
            return 0
        encoded = [json.dumps(j) for j in jobs]
        if self.is_redis_connected and self._client is not None:
            try:
                await self._client.rpush(queue_name, *encoded)
                return len(encoded)
            except Exception:
                pass
        async with self._lock:
            self._mem_queues[queue_name].extend(encoded)
        return len(encoded)

    async def dequeue_job(self, queue_name: str) -> dict[str, Any] | None:
        if self.is_redis_connected and self._client is not None:
            try:
                raw = await self._client.lpop(queue_name)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        async with self._lock:
            q = self._mem_queues.get(queue_name)
            if q:
                return json.loads(q.popleft())
            return None

    async def queue_length(self, queue_name: str) -> int:
        if self.is_redis_connected and self._client is not None:
            try:
                return int(await self._client.llen(queue_name))
            except Exception:
                pass
        async with self._lock:
            return len(self._mem_queues.get(queue_name, ()))

    # ------------------------------------------------------------------
    # Progress Tracking
    # ------------------------------------------------------------------
    async def update_progress(
        self, experiment_id: str, total: int, completed: int, failed: int
    ) -> None:
        key = f"agentbench:progress:{experiment_id}"
        fields = {
            "total": str(total),
            "completed": str(completed),
            "failed": str(failed),
            "updated_at": f"{time.time():.3f}",
        }
        if self.is_redis_connected and self._client is not None:
            try:
                await self._client.hset(key, mapping=fields)
                await self._client.expire(key, self.ttl_seconds)
                return
            except Exception:
                pass
        async with self._lock:
            self._mem_progress[key] = fields

    async def get_progress(self, experiment_id: str) -> dict[str, int]:
        key = f"agentbench:progress:{experiment_id}"
        raw: dict[str, str] = {}
        if self.is_redis_connected and self._client is not None:
            try:
                raw = await self._client.hgetall(key)
            except Exception:
                raw = {}
        if not raw:
            async with self._lock:
                raw = dict(self._mem_progress.get(key, {}))
        return {
            "total": int(raw.get("total", 0)),
            "completed": int(raw.get("completed", 0)),
            "failed": int(raw.get("failed", 0)),
        }

    # ------------------------------------------------------------------
    # Sliding-Window Rate Limiter per Provider
    # ------------------------------------------------------------------
    async def acquire_rate_limit(self, provider: str, max_per_minute: int) -> bool:
        """Return True if under provider RPM quota, otherwise sleep briefly or return False."""
        now = time.time()
        window_start = now - 60.0
        key = f"agentbench:ratelimit:{provider}"
        if self.is_redis_connected and self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.zremrangebyscore(key, 0, window_start)
                pipe.zcard(key)
                _, current_count = await pipe.execute()
                if int(current_count) >= max_per_minute:
                    return False
                await self._client.zadd(key, {f"{now:.6f}": now})
                await self._client.expire(key, 65)
                return True
            except Exception:
                pass

        async with self._lock:
            dq = self._mem_rate_windows[key]
            while dq and dq[0] < window_start:
                dq.popleft()
            if len(dq) >= max_per_minute:
                return False
            dq.append(now)
            return True
