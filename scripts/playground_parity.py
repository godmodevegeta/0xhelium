"""Compare the browser MuJoCo runner with native observations, actions and falls."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from robustlab.experiments.push import PushScenario
from robustlab.experiments.stack import load_stack
from robustlab.experiments.walk import EpisodeRunner
from robustlab.gate.controllers import active_version, load_controllers
from robustlab.physics.fall import nonfoot_floor_mask

ROOT = Path(__file__).resolve().parents[1]


def fixture() -> dict:
    controllers = load_controllers(ROOT)
    baseline = controllers["v0-baseline"]
    promoted = controllers[active_version(ROOT)]
    stack = load_stack(ROOT, Path(baseline.policy_path), "fall-contact")
    trials = []
    for label, controller in (("v0", baseline), ("v1", promoted)):
        current = controller.apply(stack)
        for attack in (False, True):
            runner = EpisodeRunner(current.model, current.ids, current.policy, current.actor)
            push = PushScenario(100, (0, -1, 0), 2.0, 0.1) if attack else None
            runner.reset((1.0, 0.0, 0.0), push)
            vectors = []
            for tick in range(250):
                obs = runner.obs.tolist()
                action = runner.tick().tolist()
                if tick < 5 or attack and 100 <= tick <= 105:
                    vectors.append({"tick": tick, "obs": obs, "action": action})
                if runner.monitor.result().reason:
                    break
            fall = runner.monitor.result()
            trials.append(
                {
                    "controller": label,
                    "attack": attack,
                    "vectors": vectors,
                    "fall": {"reason": fall.reason, "time": fall.time_s} if fall.reason else None,
                    "forward_m": float(runner.data.qpos[0]),
                }
            )
    return {"trials": trials, "nonfoot": nonfoot_floor_mask(stack.model, stack.ids).tolist()}


if __name__ == "__main__":
    subprocess.run(
        ["node", "scripts/playground-parity.mjs"],
        cwd=ROOT / "web",
        input=json.dumps(fixture()),
        text=True,
        check=True,
    )
