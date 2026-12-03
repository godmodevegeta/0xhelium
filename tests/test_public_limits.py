"""Public-deployment bounds (release readiness): job-start rate limits, proxy-aware client
identity, a bounded replay queue, a daily LLM cap, path-free error text, and no API route that can
promote a policy or touch the registry."""

from __future__ import annotations

import hashlib
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import REPO_ROOT
from robustlab.api.app import ServerSettings, create_app
from robustlab.llm.openrouter import CompileError, OpenRouterCompiler, RateLimiter
from test_openrouter import GOOD, KEY, answer
from test_suite_config import BASE


def _client(tmp_path, **kw):
    small = tmp_path / "small-suite.json"
    small.write_text(json.dumps({**BASE, "name": "api-small"}))
    settings = ServerSettings(root=REPO_ROOT, runs_dir=tmp_path / "runs", live_suite=small,
                              web_dist=tmp_path / "no-dist", hardening_workers=1, **kw)  # fmt: skip
    return TestClient(create_app(settings, compiler=OpenRouterCompiler(api_key=None)))


def _idle(c, timeout: float = 60.0) -> None:
    """Wait for background runs: a run left simulating would leak into later tests (e.g. a test
    that installs a global MuJoCo callback)."""
    deadline = time.monotonic() + timeout
    while c.app.state.jobs._busy():
        assert time.monotonic() < deadline, "background run did not finish"
        time.sleep(0.05)


def _registry_digest() -> str:
    h = hashlib.sha256()
    for p in sorted((REPO_ROOT / "policies/registry").rglob("*.json")):
        h.update(p.relative_to(REPO_ROOT).as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def test_job_starts_are_rate_limited_per_client(tmp_path) -> None:
    url = "/api/presets/live-stress/runs"
    with _client(tmp_path, job_starts_per_client=1, trust_proxy=True) as c:
        first = c.post(url, json={"seed": 1}, headers={"X-Forwarded-For": "203.0.113.5"})
        assert first.status_code == 202
        again = c.post(url, json={"seed": 2}, headers={"X-Forwarded-For": "203.0.113.5, 10.0.0.1"})
        assert again.status_code == 429 and int(again.headers["Retry-After"]) >= 1
        other = c.post(url, json={"seed": 3}, headers={"X-Forwarded-For": "198.51.100.7"})
        assert other.status_code in (202, 409)  # its own budget; 409 = the first run still busy
        _idle(c)


def test_forwarded_header_is_ignored_without_trust_proxy(tmp_path) -> None:
    url = "/api/presets/live-stress/runs"
    with _client(tmp_path, job_starts_per_client=1) as c:
        assert c.post(url, json={"seed": 1}, headers={"X-Forwarded-For": "a"}).status_code == 202
        spoofed = c.post(url, json={"seed": 2}, headers={"X-Forwarded-For": "b"})
        assert spoofed.status_code == 429
        _idle(c)


def test_demo_mode_keeps_single_scenarios_and_recorded_replays(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ROBUSTLAB_DEMO_MODE", "1")
    with _client(tmp_path, demo_mode=ServerSettings.from_env().demo_mode) as c:
        config = c.get("/api/scenarios/config").json()
        assert config["demo_mode"] is True
        scenario = config["presets"][0]["scenario"]
        blocked = (
            ("/api/presets/live-stress/runs", {}),
            ("/api/discovery/runs", {"algorithm": "cmaes", "budget": 64, "seed": 0}),
            ("/api/hardening/runs", {}),
            ("/api/scenarios/runs", {"scenario": scenario, "mode": "suite"}),
        )
        for url, body in blocked:
            assert c.post(url, json=body).status_code == 403
        assert c.post("/api/scenarios/runs", json={"scenario": scenario}).status_code == 202
        replay = c.get("/api/gate/replay?candidate=cand-ea7b9dbc0bbd&episode=lt-m4-cmaes-s7")
        assert replay.status_code == 200
        _idle(c)


def test_full_replay_queue_is_a_503_not_a_hang(tmp_path) -> None:
    with _client(tmp_path, replay_queue=0) as c:
        r = c.get("/api/presets/hidden-phase/replay/611")
        assert r.status_code == 503 and r.headers["Retry-After"] == "2"
        assert "busy" in r.json()["detail"]


def test_daily_llm_cap() -> None:
    c = OpenRouterCompiler(api_key=KEY, transport=httpx.MockTransport(answer(json.dumps(GOOD))),
                           daily_limiter=RateLimiter(per_client=1, total=5, window_s=86400))  # fmt: skip
    assert c.compile("wet tile, shove from the left", client="x")["valid"]
    with pytest.raises(CompileError) as info:
        c.compile("again", client="x")
    assert info.value.code == "daily_limit" and info.value.status == 429
    assert c.status()["limits"]["daily"] == {"per_client_per_day": 1, "total_per_day": 5}


def test_no_route_can_promote_or_write_the_registry(tmp_path) -> None:
    before = _registry_digest()
    with _client(tmp_path) as c:
        app = c.app
        for route in app.routes:
            path, methods = getattr(route, "path", ""), getattr(route, "methods", set()) or set()
            if path.startswith(("/api/gate", "/api/controllers")):
                assert methods <= {"GET", "HEAD"}, (path, methods)
            assert "promot" not in path and "registry" not in path, path
        assert c.post("/api/gate", json={}).status_code == 405
        assert c.get("/api/controllers").status_code == 200
    assert _registry_digest() == before


def test_error_text_has_no_server_paths(tmp_path) -> None:
    with _client(tmp_path) as c:
        jobs = c.app.state.jobs
        text = jobs.public_error(FileNotFoundError(f"{REPO_ROOT}/runs/x/y.json missing"))
    assert str(REPO_ROOT) not in text and text.startswith("FileNotFoundError: …/runs/x")
