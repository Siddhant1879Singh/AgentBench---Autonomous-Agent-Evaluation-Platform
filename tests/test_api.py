"""End-to-end FastAPI endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from agentbench.api.app import create_app
from agentbench.config import Settings


def test_api_end_to_end(tmp_path) -> None:
    db_file = tmp_path / "api_test.db"
    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        redis_url="redis://localhost:6399/0",
        offline_simulation=True,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["tasks_loaded"] == 220
        assert len(h_data["providers"]) == 4

        providers = client.get("/api/v1/providers")
        assert providers.status_code == 200
        assert providers.json()["count"] == 4

        tasks_resp = client.get("/api/v1/tasks?limit=10")
        assert tasks_resp.status_code == 200
        assert tasks_resp.json()["total"] == 220
        assert len(tasks_resp.json()["items"]) == 10

        # Run baseline experiment on 12 tasks
        exp_a = client.post(
            "/api/v1/experiments",
            json={
                "name": "api-baseline",
                "agent_config": {
                    "provider": "openai",
                    "model": "openai/gpt-4o",
                    "model_version": "2024-11-20",
                    "enable_judge": True,
                },
                "limit": 12,
                "seeds": [42],
            },
        )
        assert exp_a.status_code == 200
        exp_a_id = exp_a.json()["experiment_id"]
        assert exp_a.json()["completed_runs"] == 12

        # Run candidate experiment on 12 tasks with different provider (groq)
        exp_b = client.post(
            "/api/v1/experiments",
            json={
                "name": "api-candidate",
                "agent_config": {
                    "provider": "groq",
                    "model": "groq/llama-3.3-70b-versatile",
                    "model_version": "v1",
                    "enable_judge": True,
                },
                "limit": 12,
                "seeds": [42],
            },
        )
        assert exp_b.status_code == 200
        exp_b_id = exp_b.json()["experiment_id"]

        runs_resp = client.get(f"/api/v1/experiments/{exp_a_id}/runs")
        assert runs_resp.status_code == 200
        assert runs_resp.json()["total"] == 12
        first_run_id = runs_resp.json()["items"][0]["run_id"]

        traces_resp = client.get(f"/api/v1/runs/{first_run_id}/traces")
        assert traces_resp.status_code == 200
        assert len(traces_resp.json()) >= 1

        cmp_resp = client.post(
            "/api/v1/regression/compare",
            json={
                "baseline_experiment_id": exp_a_id,
                "candidate_experiment_id": exp_b_id,
            },
        )
        assert cmp_resp.status_code == 200
        assert cmp_resp.json()["paired_tasks"] == 12

        cal_resp = client.post("/api/v1/calibration/run", json={})
        assert cal_resp.status_code == 200
        cal_data = cal_resp.json()
        assert cal_data["meets_target_80_pct"] is True
        assert cal_data["calibrated_agreement"] >= 0.80
