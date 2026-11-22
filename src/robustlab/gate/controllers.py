"""Controllers from the policy registry, for running new experiments with a chosen version.

A registry version is the frozen `go1-walk-s0` actor (v0) or that actor plus a gate-promoted
reflex (v1, ...). `Controller.apply(stack)` returns a Stack whose actor is that controller; the
model, scene, observation contract and physics are unchanged. Every input is checked against the
hashes recorded in the registry. Read-only: nothing here writes the registry.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from robustlab.adapt.reflex import Calibration, ReflexActor, validate_params
from robustlab.gate.registry import BASELINE_VERSION, read_active, registry_dir


class ControllerError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Controller:
    version: str
    parent: str | None
    policy_path: str
    policy_sha256: str
    reflex_record: str | None = None
    reflex_record_sha256: str | None = None
    candidate_id: str | None = None
    gate: str | None = None
    vector: tuple[float, ...] | None = None
    calibration: Calibration | None = None

    @property
    def is_baseline(self) -> bool:
        return self.vector is None

    def info(self) -> dict:
        """What is recorded in run requests and provenance."""
        return {
            "version": self.version,
            "kind": "frozen policy" if self.is_baseline else "frozen policy + reflex",
            "policy_sha256": self.policy_sha256,
            "candidate_id": self.candidate_id,
            "reflex_record": self.reflex_record,
            "reflex_record_sha256": self.reflex_record_sha256,
            "promoted_by": self.gate,
        }

    def apply(self, stack):
        """A Stack running this controller (the same Stack for the baseline)."""
        if stack.policy.sha256 != self.policy_sha256:
            raise ControllerError(f"{self.version} was registered for another base policy")
        if self.is_baseline:
            return stack
        actor = ReflexActor(stack.actor, stack.policy, self.calibration, self.vector)
        return dataclasses.replace(stack, actor=actor, controller=self.info())


def load_controllers(root: Path) -> dict[str, Controller]:
    """Every registered version, verified. Raises ControllerError on any mismatch."""
    root = Path(root)
    out: dict[str, Controller] = {}
    for path in sorted((registry_dir(root) / "versions").glob("v*.json")):
        doc = json.loads(path.read_text())
        version = doc["version"]
        policy = doc["policy"]
        if _sha(root / policy["path"]) != policy["sha256"]:
            raise ControllerError(f"{version}: policy file does not match its recorded SHA-256")
        reflex = doc.get("reflex")
        if reflex is None:
            out[version] = Controller(version, doc.get("parent"), policy["path"], policy["sha256"])
            continue
        record_path = root / reflex["record"]
        if _sha(record_path) != reflex["record_sha256"]:
            raise ControllerError(f"{version}: reflex record does not match its recorded SHA-256")
        record = json.loads(record_path.read_text())
        if record["base_policy"]["sha256"] != policy["sha256"]:
            raise ControllerError(f"{version}: reflex record was made for another base policy")
        calibration = Calibration.from_dict(record["calibration"])
        if calibration.sha256() != record["calibration"]["sha256"]:
            raise ControllerError(f"{version}: calibration content hash mismatch")
        vector = tuple(float(v) for v in validate_params(record["reflex"]["vector"]))
        out[version] = Controller(version, doc.get("parent"), policy["path"], policy["sha256"],
                                  reflex["record"], reflex["record_sha256"],
                                  doc.get("candidate_id"), doc.get("gate"), vector,
                                  calibration)  # fmt: skip
    if BASELINE_VERSION not in out:
        raise ControllerError("the registry has no frozen baseline version")
    return out


def resolve(controllers: dict[str, Controller], version: str | None) -> Controller:
    """`None` = the frozen baseline (the default for new experiments)."""
    key = version or BASELINE_VERSION
    if key not in controllers:
        raise ControllerError(f"unknown policy version {key!r}; registered: {sorted(controllers)}")
    return controllers[key]


def active_version(root: Path) -> str | None:
    active = read_active(root)
    return None if active is None else active["active"]
