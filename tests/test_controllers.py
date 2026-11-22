"""Policy selection for new experiments (release readiness): registry controllers are verified,
the baseline is untouched, the promoted controller reproduces the gate's recorded episodes, and
the API records which controller every new run used."""

from __future__ import annotations

import json
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from conftest import REPO_ROOT
from robustlab.api.app import ServerSettings, create_app
from robustlab.experiments.stack import load_stack
from robustlab.experiments.suite import trajectory_digest
from robustlab.experiments.walk import EpisodeConfig, EpisodeRunner, WalkCriteria
from robustlab.gate.config import load_gate
from robustlab.gate.controllers import ControllerError, load_controllers, resolve
from robustlab.llm.openrouter import OpenRouterCompiler
from robustlab.physics.scenario_model import MODEL_CACHE
from test_suite_config import BASE

V1 = "v1-cand-ea7b9dbc0bbd"


@pytest.fixture(scope="module")
def stack():
    return load_stack(REPO_ROOT, REPO_ROOT / "policies/go1-walk-s0.json", "fall-contact")


def test_registry_controllers_are_verified(stack) -> None:
    controllers = load_controllers(REPO_ROOT)
    assert set(controllers) == {"v0-baseline", V1}
    v0 = resolve(controllers, None)
    assert v0.version == "v0-baseline" and v0.apply(stack) is stack
    assert "controller" not in stack.policy_info  # v0 records keep their M0-M6 shape
    v1 = controllers[V1].apply(stack)
    assert v1.actor is not stack.actor and v1.model is stack.model
    assert v1.policy_info["controller"]["version"] == V1
    with pytest.raises(ControllerError):
        resolve(controllers, "v9-nope")


def test_tampered_reflex_record_is_refused(tmp_path) -> None:
    for rel in ("policies", "presets/m6-candidates-v1"):
        shutil.copytree(REPO_ROOT / rel, tmp_path / rel)
    record = tmp_path / "presets/m6-candidates-v1/seed0.json"
    doc = json.loads(record.read_text())
    doc["reflex"]["vector"][0] += 0.01
    record.write_text(json.dumps(doc))
    with pytest.raises(ControllerError, match="reflex record"):
        load_controllers(tmp_path)


@pytest.mark.parametrize("version,who", [("v0-baseline", "baseline"), (V1, "cand-ea7b9dbc0bbd")])
def test_selected_controller_reproduces_the_gate_record(stack, version, who) -> None:
    """A nominal gate walk where the reflex is active on 97% of ticks: same digest as the gate."""
    gate = load_gate(REPO_ROOT / "examples/m7/gate-v1.json", REPO_ROOT)
    result = json.loads((REPO_ROOT / "presets/m7-gate-v1/gate_result.json").read_text())
    i = next(k for k, s in enumerate(gate.nominal) if s.id == "g-5kg-forward")
    spec = gate.nominal[i]
    run = resolve(load_controllers(REPO_ROOT), version).apply(stack)
    entry = MODEL_CACHE.get(run, spec.ground_friction_mu, spec.payload)
    runner = EpisodeRunner(entry.model, entry.ids, run.policy, run.actor, WalkCriteria())
    record = runner.run(EpisodeConfig(spec.command, spec.horizon_s, 0))
    assert trajectory_digest(record) == result["outcomes"][who]["nominal"][i]["digest_up_to_stop"]


def _client(tmp_path):
    small = tmp_path / "small-suite.json"
    small.write_text(json.dumps({**BASE, "name": "api-small"}))
    settings = ServerSettings(root=REPO_ROOT, runs_dir=tmp_path / "runs", live_suite=small,
                              web_dist=tmp_path / "no-dist", hardening_workers=1)  # fmt: skip
    return TestClient(create_app(settings, compiler=OpenRouterCompiler(api_key=None)))


def test_api_lists_controllers_and_records_the_choice(tmp_path) -> None:
    with _client(tmp_path) as c:
        info = c.get("/api/controllers").json()
        by = {x["version"]: x for x in info["controllers"]}
        assert info["default"] == "v0-baseline" and by[V1]["active"]
        assert by[V1]["gate_status"]["status"] == "promoted"
        assert (
            info["caveat"]["regressions"] == 16
            and "not better everywhere" in info["caveat"]["text"]
        )
        url = "/api/presets/live-stress/runs"
        assert c.post(url, json={"controller": "v9-nope"}).status_code == 422
        assert c.post(url, json={"controller": "../x"}).status_code == 422
        run_id = c.post(url, json={"seed": 3, "controller": V1}).json()["run_id"]
        deadline = time.monotonic() + 60
        while (status := c.get(f"/api/runs/{run_id}").json())["status"] not in ("done", "failed"):
            assert time.monotonic() < deadline
            time.sleep(0.1)
        assert status["status"] == "done" and status["controller"] == V1
        assert f"--controller {V1}" in status["reproduce"]
        assert status["summary"]["provenance"]  # report written
        replay = c.get(f"/api/runs/{run_id}/trials/0/replay").json()
        assert replay["controller"]["version"] == V1
        listed = c.get("/api/presets/live-stress").json()["runs"]
        assert listed[0]["run_id"] == run_id and listed[0]["controller"] == V1
        (path,) = (tmp_path / "runs").rglob(f"{run_id}/experiment.json")
        report = json.loads(path.read_text())
        assert report["provenance"]["policy"]["controller"]["version"] == V1
