"""FastAPI application: presets, live experiment runs and replays.

Start with `uv run robustlab serve` (or `uvicorn robustlab.api.app:create_app --factory`).
Simulations run on the JobManager's worker threads, never on the event loop.
"""

from __future__ import annotations

import asyncio
import os
import platform
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from robustlab import __version__
from robustlab.api.jobs import BusyError, JobManager, ReplayQueueFull, Worker
from robustlab.api.presets import (
    DISCOVERY_COMPARISON_DIR,
    HIDDEN_PHASE_DIR,
    LIVE_STRESS_DIR,
    PresetError,
    hidden_phase_summary,
    load_preset,
    report_summary,
)
from robustlab.experiments.suite import load_suite_config, run_trial
from robustlab.experiments.trace import read_run, trajectory_dict
from robustlab.experiments.walk import EpisodeRunner, WalkCriteria
from robustlab.gate.controllers import ControllerError
from robustlab.replay import model_payload, replay_payload


@dataclass(frozen=True)
class ServerSettings:
    root: Path
    runs_dir: Path
    live_suite: Path
    web_dist: Path
    discovery_timeout_s: float = 120.0
    hardening_wall_clock_s: float = 60.0
    hardening_workers: int = 0  # 0 = automatic (cpu_count - 2, at most 8)
    # Public deployment bounds (docs/deployment.md)
    trust_proxy: bool = False  # take the client from X-Forwarded-For (only behind a known proxy)
    job_starts_per_client: int = 12  # expensive job starts per client per 10 minutes
    job_starts_total: int = 60  # all clients, per 10 minutes
    replay_queue: int = 8  # replays waiting for the replay worker before 503
    demo_mode: bool = False  # single scenarios and replays on small public instances

    @classmethod
    def from_env(cls) -> ServerSettings:
        root = Path(os.environ.get("ROBUSTLAB_ROOT", ".")).resolve()
        return cls(
            root=root,
            runs_dir=Path(os.environ.get("ROBUSTLAB_RUNS_DIR", root / "runs" / "web")),
            live_suite=Path(
                os.environ.get("ROBUSTLAB_LIVE_SUITE", root / LIVE_STRESS_DIR / "suite.json")
            ),
            web_dist=Path(os.environ.get("ROBUSTLAB_WEB_DIST", root / "web" / "dist")),
            discovery_timeout_s=float(os.environ.get("ROBUSTLAB_DISCOVERY_TIMEOUT_S", "120")),
            hardening_wall_clock_s=float(os.environ.get("ROBUSTLAB_HARDENING_WALL_S", "60")),
            hardening_workers=int(os.environ.get("ROBUSTLAB_HARDENING_WORKERS", "0")),
            trust_proxy=os.environ.get("ROBUSTLAB_TRUST_PROXY", "0") == "1",
            job_starts_per_client=int(os.environ.get("ROBUSTLAB_JOB_STARTS_PER_CLIENT", "12")),
            job_starts_total=int(os.environ.get("ROBUSTLAB_JOB_STARTS_TOTAL", "60")),
            replay_queue=int(os.environ.get("ROBUSTLAB_REPLAY_QUEUE", "8")),
            demo_mode=os.environ.get("ROBUSTLAB_DEMO_MODE", "0") == "1",
        )


CONTROLLER = Field(
    default=None,
    pattern=r"^v\d{1,3}-[A-Za-z0-9._-]{1,48}$",
    description="policy registry version; default: the frozen baseline v0",
)


class LiveRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int | None = Field(default=None, ge=0, lt=2**64)
    controller: str | None = CONTROLLER


class DiscoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: Literal["random", "cmaes"]
    budget: int = Field(default=64, ge=8, le=256, multiple_of=8)
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    shrink_budget: int = Field(default=32, ge=0, le=128)
    controller: str | None = CONTROLLER


def _episode_outcome(summary: dict) -> dict:
    keys = ("outcome", "reason", "fall_time_s", "numerical_time_s", "time_after_start_s",
            "events", "first_nonfoot_body", "forward_progress_m")  # fmt: skip
    return {k: summary.get(k) for k in keys}


class ScenarioBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: dict


class CompileBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(max_length=4000)  # the compiler enforces its own, smaller limit


class ScenarioRunBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: dict
    mode: Literal["single", "suite"] = "single"
    trials: int = Field(default=16, ge=2, le=32)
    interval_s: tuple[float, float] = (2.0, 3.024)
    method: Literal["stratified", "grid"] = "stratified"
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    compile_id: str | None = Field(default=None, pattern=r"^cp-\d{8}T\d{6}Z-[0-9a-f]{8}$")
    controller: str | None = CONTROLLER


class HardeningRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    generations: int = Field(default=12, ge=1, le=30)
    focus: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,64}$")


def create_app(settings: ServerSettings | None = None, compiler=None) -> FastAPI:
    """`compiler` defaults to `OpenRouterCompiler.from_env()` (tests inject a mocked one)."""
    settings = settings or ServerSettings.from_env()
    hidden = load_preset(settings.root, HIDDEN_PHASE_DIR)
    live = load_preset(settings.root, LIVE_STRESS_DIR)
    hidden_report = hidden.json("experiment.json")
    hidden_view = hidden_phase_summary(hidden, hidden_report)
    hidden_trials = {t["start_substep"]: t for t in hidden_report["trials"]}
    hidden_config = load_suite_config(hidden_report["config"])
    live_reference = report_summary(live.json("reference-grid-256.json"))
    comparison = load_preset(settings.root, DISCOVERY_COMPARISON_DIR)
    comparison_summary = comparison.json("summary.json")
    jobs = JobManager(
        settings.root,
        settings.runs_dir,
        settings.live_suite,
        live.meta,
        discovery_timeout_s=settings.discovery_timeout_s,
        replay_queue=settings.replay_queue,
    )
    model_cache: dict[str, dict] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        jobs.shutdown()

    app = FastAPI(title="Robustness Studio", version=__version__, lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.state.jobs = jobs
    app.state.settings = settings

    from robustlab.llm.openrouter import RateLimiter

    starts = RateLimiter(per_client=settings.job_starts_per_client,
                         total=settings.job_starts_total, window_s=600.0)  # fmt: skip

    def client_id(request: Request) -> str:
        if settings.trust_proxy:
            forwarded = request.headers.get("x-forwarded-for", "")
            if forwarded.strip():
                return forwarded.split(",")[0].strip()[:64]
        return request.client.host if request.client else "unknown"

    def allow_start(request: Request) -> None:
        """Bound expensive job starts per client and overall (429 with Retry-After)."""
        wait_s = starts.check(client_id(request))
        if wait_s is not None:
            raise HTTPException(429, f"too many runs started; try again in {wait_s:.0f} s",
                                headers={"Retry-After": str(max(1, round(wait_s)))})  # fmt: skip

    def require_live_batch() -> None:
        if settings.demo_mode:
            raise HTTPException(403, "The public demo runs single scenarios and replays.")

    @app.exception_handler(ReplayQueueFull)
    async def replay_queue_full(_request: Request, exc: ReplayQueueFull):
        return JSONResponse(status_code=503, headers={"Retry-After": "2"},
                            content={"detail": f"the replay worker is busy ({exc}); retry shortly"})  # fmt: skip

    @app.exception_handler(PresetError)
    async def preset_error(_request: Request, exc: PresetError):
        return JSONResponse(status_code=500, content={"detail": f"preset error: {exc}"})

    async def wait(future):
        return await asyncio.wrap_future(future)

    # Which source revision is running: DEPLOYED_COMMIT is written by the container build (the
    # image has no .git); a checkout reports its git revision.
    deployed = settings.root / "DEPLOYED_COMMIT"
    if deployed.is_file():
        commit, _, committed = deployed.read_text().strip().partition(" ")
        build = {"commit": commit, "committed": committed or None, "source": "container build"}
    else:
        from robustlab.experiments.trace import git_revision

        build = {**git_revision(settings.root), "source": "git checkout"}

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "robustlab": __version__,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "presets": {
                "hidden-phase": hidden.meta["version"],
                "live-stress": live.meta["version"],
            },
            "physics": "native MuJoCo on the server; the browser only replays recorded poses",
            "build": build,
            "limits": {
                "concurrent_jobs": 1,
                "job_starts_per_client_per_10min": settings.job_starts_per_client,
                "job_starts_total_per_10min": settings.job_starts_total,
                "replay_queue": settings.replay_queue,
                "discovery_timeout_s": settings.discovery_timeout_s,
                "hardening_wall_clock_s": settings.hardening_wall_clock_s,
            },
        }

    @app.get("/api/model")
    async def model():
        if "model" not in model_cache:

            def build(worker: Worker) -> dict:
                return model_payload(worker.stack(jobs.live_config.scene).model)

            model_cache["model"] = await wait(jobs.replays.submit(build))
        return model_cache["model"]

    @app.get("/api/presets/hidden-phase")
    async def hidden_phase():
        return hidden_view

    @app.get("/api/presets/hidden-phase/replay/{start_substep}")
    async def hidden_phase_replay(start_substep: int):
        recorded = hidden_trials.get(start_substep)
        if recorded is None:
            raise HTTPException(404, f"start substep {start_substep} was not tested")

        def compute(worker: Worker) -> dict:
            stack = worker.stack(hidden_config.scene)
            criteria = WalkCriteria()
            runner = EpisodeRunner(stack.model, stack.ids, stack.policy, stack.actor, criteria)
            trial, (nominal, _), (attacked, _) = run_trial(
                hidden_config, runner, recorded["trial"], start_substep,
                recorded["stratum_substeps"], criteria,
            )  # fmt: skip
            checks = {
                case: {
                    "recorded_digest": recorded[case]["digest"],
                    "resimulated_digest": trial[case]["digest"],
                    "digest_match": recorded[case]["digest"] == trial[case]["digest"],
                    "recorded_outcome": recorded[case]["outcome"],
                    "resimulated_outcome": trial[case]["outcome"],
                    "outcome_match": recorded[case]["outcome"] == trial[case]["outcome"],
                }
                for case in ("nominal", "attacked")
            }
            verification = {
                "all_match": all(c["digest_match"] and c["outcome_match"] for c in checks.values()),
                "cases": checks,
                "recorded_commit": hidden_report["provenance"]["git"]["commit"],
            }
            return replay_payload(
                stack.model,
                (trajectory_dict(nominal), _episode_outcome(trial["nominal"])),
                (trajectory_dict(attacked), _episode_outcome(trial["attacked"])),
                trial["push"],
                source="re-simulated",
                verification=verification,
                extra={
                    "start_substep": start_substep,
                    "start_s": trial["start_s"],
                    "controller": {"version": "v0-baseline"},
                },
            )

        return await wait(jobs.replay(("hidden-phase", start_substep), compute))

    @app.get("/api/presets/live-stress")
    async def live_stress():
        return {
            "preset": {
                "id": live.meta["id"],
                "version": live.meta["version"],
                "title": live.meta["title"],
                "source": live.meta["source"],
                "files": live.meta["files"],
            },
            "config": jobs.live_config.to_dict(),
            "trials": jobs.live_config.trials,
            "reference": {
                "result_origin": "precomputed",
                "name": live_reference["name"],
                "aggregates": live_reference["aggregates"],
                "stance_table": live_reference["stance_table"],
                "provenance": live_reference["provenance"],
                "interpretation": live_reference["interpretation"],
            },
            "runs": jobs.list_runs(),
        }

    @app.post("/api/presets/live-stress/runs", status_code=202)
    async def start_live_run(request: Request, body: LiveRunRequest | None = None):
        require_live_batch()
        allow_start(request)
        body = body or LiveRunRequest()
        try:
            job = jobs.start_live_run(body.seed, body.controller)
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ControllerError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"run_id": job.run_id, "seed": job.seed, "total": job.total, "status": job.status}

    @app.get("/api/runs/{run_id}")
    async def run_status(run_id: str):
        status = jobs.run_status(run_id)
        if status is None:
            raise HTTPException(404, "unknown run")
        if status.get("report"):
            report = status.pop("report")
            status["summary"] = report_summary(report)
            status["timing"] = report["timing"]
        return status

    @app.get("/api/runs/{run_id}/trials/{trial}/replay")
    async def run_replay(run_id: str, trial: int):
        status = jobs.run_status(run_id)
        if status is None or status.get("status") != "done":
            raise HTTPException(404, "unknown or unfinished run")
        report = status["report"]
        if not 0 <= trial < len(report["trials"]):
            raise HTTPException(404, "unknown trial")
        record = report["trials"][trial]
        paths = record.get("trajectories")
        if not paths:
            raise HTTPException(404, "trajectories were not saved for this run")
        run_dir = jobs.run_dir(run_id)

        def compute(worker: Worker) -> dict:
            stack = worker.stack(report["config"]["scene"])
            loaded = {case: read_run(run_dir / paths[case])[0] for case in ("nominal", "attacked")}
            return replay_payload(
                stack.model,
                (loaded["nominal"], _episode_outcome(record["nominal"])),
                (loaded["attacked"], _episode_outcome(record["attacked"])),
                record["push"],
                source="recorded",
                extra={
                    "run_id": run_id,
                    "trial": trial,
                    "start_s": record["start_s"],
                    "controller": {"version": status.get("controller") or "v0-baseline"},
                },
            )

        return await wait(jobs.replay((run_id, trial), compute))

    # ------------------------------------------------------------------ failure discovery

    @app.get("/api/discovery")
    async def discovery_info():
        from robustlab.search.space import bounds_record

        return {
            "bounds": bounds_record(),
            "defaults": {"budget": 64, "shrink_budget": 32},
            "limits": {
                "budget": {"min": 8, "max": 256, "multiple_of": 8},
                "shrink_budget": {"min": 0, "max": 128},
                "timeout_s": settings.discovery_timeout_s,
            },
            "fixed": {
                "command": [1.0, 0.0, 0.0],
                "horizon_s": 5.0,
                "scene": "fall-contact",
                "initial_state": "nominal reset",
            },
            "comparison": {
                "result_origin": "precomputed",
                "preset": {k: comparison.meta[k] for k in ("id", "version", "title", "source")},
                "protocol": comparison_summary["protocol"],
                "aggregate": comparison_summary["aggregate"],
                "paired": comparison_summary["paired"],
                "found_failure_fisher_p_two_sided": comparison_summary[
                    "found_failure_fisher_p_two_sided"
                ],
                "rows": comparison_summary["rows"],
                "git": comparison_summary["git"],
            },
            "runs": jobs.list_discoveries(),
        }

    @app.post("/api/discovery/runs", status_code=202)
    async def start_discovery(body: DiscoveryRequest, request: Request):
        require_live_batch()
        allow_start(request)
        from robustlab.search.engine import SearchConfigError

        try:
            job = jobs.start_discovery(body.algorithm, body.budget, body.seed, body.shrink_budget,
                                       body.controller)  # fmt: skip
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (SearchConfigError, ControllerError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"run_id": job.run_id, "request": job.request, "status": job.status}

    @app.get("/api/discovery/runs/{run_id}")
    async def discovery_status(run_id: str):
        status = jobs.discovery_status(run_id)
        if status is None:
            raise HTTPException(404, "unknown discovery run")
        return status

    @app.post("/api/discovery/runs/{run_id}/cancel", status_code=202)
    async def cancel_discovery(run_id: str):
        if jobs.discovery_status(run_id) is None:
            raise HTTPException(404, "unknown discovery run")
        if not jobs.cancel_discovery(run_id):
            raise HTTPException(409, "run is not active")
        return {"run_id": run_id, "cancel_requested": True}

    @app.get("/api/discovery/runs/{run_id}/replay")
    async def discovery_replay(run_id: str, which: Literal["final", "search"] = "final"):
        from robustlab.search.engine import PhysicsEvaluator
        from robustlab.search.space import Candidate

        record = jobs.discovery_record(run_id)
        if record is None:
            raise HTTPException(404, "unknown or unfinished discovery run")
        if which == "final":
            source = record.get("final")
        else:
            source = record["confirmation"]["confirmed"]
        if source is None:
            raise HTTPException(404, "this run has no confirmed failure to replay")
        c = source["candidate"]
        candidate = Candidate(c["force_n"], c["direction_deg"], c["start_substep"],
                              c["duration_substeps"])  # fmt: skip
        recorded_digest = source["digest"]
        try:  # re-simulate with the controller the run used
            ctrl = jobs.controller(
                (record.get("request") or {}).get("controller", {}).get("version")
            )
        except ControllerError as exc:
            raise HTTPException(404, f"cannot replay: {exc}") from exc

        def compute(worker: Worker) -> dict:
            evaluator = worker.cache.get(f"evaluator:{ctrl.version}")
            if evaluator is None:
                evaluator = worker.cache[f"evaluator:{ctrl.version}"] = PhysicsEvaluator(
                    worker.stack("fall-contact", ctrl)
                )
            trial, (nominal, _), (attacked, _) = evaluator.paired_trial(candidate)
            match = trial["attacked"]["digest"] == recorded_digest
            verification = {
                "all_match": match and trial["attacked"]["outcome"] == "fell",
                "recorded_commit": record["provenance"]["git"]["commit"],
                "cases": {
                    "attacked": {
                        "recorded_digest": recorded_digest,
                        "resimulated_digest": trial["attacked"]["digest"],
                        "digest_match": match,
                        "recorded_outcome": "fell",
                        "resimulated_outcome": trial["attacked"]["outcome"],
                        "outcome_match": trial["attacked"]["outcome"] == "fell",
                    }
                },
            }
            return replay_payload(
                evaluator.stack.model,
                (trajectory_dict(nominal), _episode_outcome(trial["nominal"])),
                (trajectory_dict(attacked), _episode_outcome(trial["attacked"])),
                trial["push"],
                source="re-simulated",
                verification=verification,
                extra={"run_id": run_id, "which": which, "candidate": source["candidate"],
                       "stance_at_start": trial["stance_at_start"], "start_s": trial["start_s"],
                       "controller": ctrl.info()},
            )  # fmt: skip

        return await wait(jobs.replay(("discovery", run_id, which), compute))

    # ------------------------------------------------------------------ scenario designer (M5)

    from robustlab.api.scenarios import ScenarioService

    scenarios = ScenarioService(settings, jobs, compiler)
    app.state.scenarios = scenarios

    def _validation_failure(exc) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": {
            "code": "invalid_scenario", "message": "the scenario did not validate",
            "errors": exc.errors}})  # fmt: skip

    @app.get("/api/scenarios/config")
    async def scenarios_config():
        return {**scenarios.config(), "demo_mode": settings.demo_mode}

    @app.post("/api/scenarios/validate")
    async def scenarios_validate(body: ScenarioBody):
        from robustlab.scenarios.schema import ScenarioError, validate

        try:
            validated = validate(body.scenario)
        except ScenarioError as exc:
            return {"valid": False, "errors": exc.errors}
        return await wait(jobs.replays.submit(lambda w: scenarios.preview(w, validated)))

    @app.post("/api/scenarios/compile")
    async def scenarios_compile(body: CompileBody, request: Request):
        from robustlab.llm.openrouter import CompileError

        client = client_id(request)
        try:
            result = await asyncio.to_thread(scenarios.compile, body.prompt, client)
        except CompileError as exc:
            return JSONResponse(status_code=exc.status, content={"detail": exc.to_dict()})
        if result.get("valid"):
            from robustlab.scenarios.schema import validate

            validated = validate(result["scenario"])
            preview = await wait(jobs.replays.submit(lambda w: scenarios.preview(w, validated)))
            # The preview validates the normalized document; keep the compile-time adjustments.
            preview["adjustments"] = result["adjustments"]
            result["preview"] = preview
        return result

    @app.post("/api/scenarios/runs", status_code=202)
    async def scenarios_start(body: ScenarioRunBody, request: Request):
        if body.mode == "suite":
            require_live_batch()
        allow_start(request)
        from robustlab.api.jobs import ScenarioRunError
        from robustlab.experiments.suite import SuiteConfigError
        from robustlab.scenarios.schema import ScenarioError, validate

        try:
            validated = validate(body.scenario)
        except ScenarioError as exc:
            return _validation_failure(exc)
        try:
            origin = scenarios.origin_for(body.compile_id, validated.scenario)
            job = jobs.start_scenario_run(
                validated,
                mode=body.mode,
                trials=body.trials,
                interval_s=body.interval_s,
                seed=body.seed,
                method=body.method,
                origin=origin,
                controller=body.controller,
            )
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (ScenarioRunError, SuiteConfigError, ControllerError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"run_id": job.run_id, "request": job.request, "status": job.status}

    @app.get("/api/scenarios/runs/{run_id}")
    async def scenarios_status(run_id: str):
        status = jobs.scenario_status(run_id)
        if status is None:
            raise HTTPException(404, "unknown scenario run")
        if status.get("status") == "done" and status["result"]["mode"] == "suite":
            from robustlab.experiments.suite import read_report

            status["summary"] = report_summary(read_report(jobs.scenario_path(run_id)))
        return status

    @app.get("/api/scenarios/runs/{run_id}/replay")
    async def scenarios_replay(
        run_id: str, trial: int = 0, ghost: Literal["primary", "matched", "original"] = "primary"
    ):
        status = jobs.scenario_status(run_id)
        if status is None or status.get("status") != "done":
            raise HTTPException(404, "unknown or unfinished scenario run")
        try:
            plan = scenarios.replay_plan(jobs.scenario_path(run_id), status["result"], trial, ghost,
                                         controller=status["request"].get("controller"))  # fmt: skip
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return await wait(
            jobs.replay(("scenario", run_id, trial, plan["ghost"]["kind"]), plan["compute"])
        )

    # ------------------------------------------------------------------ policy hardening (M6)

    from robustlab.adapt.harden import HardenConfigError, default_workers
    from robustlab.api.gate import GateService
    from robustlab.api.hardening import PRESET_KEY, HardeningService

    gate = GateService(settings.root)
    app.state.gate = gate
    hardening = HardeningService(settings, jobs, settings.hardening_wall_clock_s,
                                 settings.hardening_workers or default_workers(),
                                 gate_status=gate.status_for)  # fmt: skip
    app.state.hardening = hardening

    @app.get("/api/hardening")
    async def hardening_info():
        return hardening.config()

    @app.post("/api/hardening/runs", status_code=202)
    async def start_hardening(request: Request, body: HardeningRequest | None = None):
        require_live_batch()
        allow_start(request)
        import secrets as _secrets

        body = body or HardeningRequest()
        seed_source = "supplied" if body.seed is not None else "drawn"
        seed = body.seed if body.seed is not None else _secrets.randbelow(2**32)
        try:
            config = hardening.make_config(seed, body.generations, body.focus)
            if body.focus is not None:
                from robustlab.adapt.harden import training_episodes

                training_episodes(hardening.sets, body.focus)
            job = jobs.start_hardening(config, seed_source=seed_source,
                                       wall_clock_s=settings.hardening_wall_clock_s)  # fmt: skip
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except HardenConfigError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"run_id": job.run_id, "request": job.request, "status": job.status}

    @app.get("/api/hardening/runs/{run_id}")
    async def hardening_status(run_id: str):
        status = jobs.hardening_status(run_id)
        if status is None:
            raise HTTPException(404, "unknown hardening run")
        return status

    @app.post("/api/hardening/runs/{run_id}/cancel", status_code=202)
    async def cancel_hardening(run_id: str):
        if jobs.hardening_status(run_id) is None:
            raise HTTPException(404, "unknown hardening run")
        if not jobs.cancel_hardening(run_id):
            raise HTTPException(409, "run is not active")
        return {"run_id": run_id, "cancel_requested": True}

    @app.get("/api/hardening/runs/{run_id}/replay")
    async def hardening_replay(
        run_id: str, episode: str, ghost: Literal["baseline", "matched"] = "baseline"
    ):
        record = hardening.record_for(run_id) if (run_id == PRESET_KEY or
                                                  jobs.hardening_path(run_id)) else None  # fmt: skip
        if record is None:
            raise HTTPException(404, "unknown or unfinished hardening run")
        try:
            compute = hardening.replay_compute(run_id, record, episode, ghost)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return await wait(jobs.replay(("hardening", run_id, episode, ghost), compute))

    # ------------------------------------------------------------------ controllers (release)

    @app.get("/api/controllers")
    async def controllers_info():
        """Registry versions selectable for new experiments (read-only)."""
        out = []
        for version, c in jobs.controllers.items():
            status = gate.status_for(c.candidate_id) if c.candidate_id else None
            out.append({**c.info(), "gate_status": status,
                        "active": version == gate.view["registry"]["active"]})  # fmt: skip
        return {
            "default": "v0-baseline",
            "controllers": out,
            "caveat": gate.caveat(),
            "semantics": "New Stress test, Discover failure and Design scenario runs use the "
            "selected version for every robot in the run. Precomputed presets and earlier runs "
            "were made with the frozen baseline v0 and are not re-labelled.",
        }

    # ------------------------------------------------------------------ regression gate (M7)

    @app.get("/api/gate")
    async def gate_info():
        return gate.view

    @app.get("/api/gate/replay")
    async def gate_replay(
        candidate: str = Query(pattern=r"^cand-[0-9a-f]{12}$"),
        episode: str = Query(pattern=r"^[A-Za-z0-9._-]{1,64}$"),
        ghost: Literal["baseline", "matched"] = "baseline",
    ):
        try:
            compute = gate.replay_compute(candidate, episode, ghost)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return await wait(jobs.replay(("gate", candidate, episode, ghost), compute))

    if settings.web_dist.is_dir():
        app.mount("/", StaticFiles(directory=settings.web_dist, html=True), name="web")
    return app
