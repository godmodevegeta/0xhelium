import loadMujoco from "@mujoco/mujoco";
import wasmUrl from "@mujoco/mujoco/mujoco.wasm?url";
import xmlUrl from "../../../assets/go1/walk.xml?url";
import calfUrl from "../../../assets/go1/assets/calf.stl?url";
import hipUrl from "../../../assets/go1/assets/hip.stl?url";
import thighUrl from "../../../assets/go1/assets/thigh.stl?url";
import thighMirrorUrl from "../../../assets/go1/assets/thigh_mirror.stl?url";
import trunkUrl from "../../../assets/go1/assets/trunk.stl?url";
import policyUrl from "../../../policies/go1-walk-s0.json?url";
import candidateUrl from "../../../presets/m6-candidates-v1/seed0.json?url";
import active from "../../../policies/registry/active.json";
import promoted from "../../../policies/registry/versions/v1-cand-ea7b9dbc0bbd.json";
import type { PolicyDocument, ReflexDocument } from "./controller";
import { createSimulation, type PlaygroundSimulation } from "./simulation";

export type { PlaygroundController, PlaygroundSimulation } from "./simulation";

const MESHES = {
  "calf.stl": calfUrl,
  "hip.stl": hipUrl,
  "thigh.stl": thighUrl,
  "thigh_mirror.stl": thighMirrorUrl,
  "trunk.stl": trunkUrl,
};

async function load(url: string): Promise<Response> {
  const response = await fetch(url);
  if (!response.ok) throw new Error("The Go1 browser assets could not be loaded.");
  return response;
}

async function checkedJson<T>(url: string, sha256: string): Promise<T> {
  const response = await load(url);
  const bytes = await response.arrayBuffer();
  // Uploaded static controller inputs must match the policy registry.
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hex = Array.from(digest, (n) => n.toString(16).padStart(2, "0")).join("");
  if (hex !== sha256) throw new Error("A browser Go1 controller input failed its integrity check.");
  return JSON.parse(new TextDecoder().decode(bytes)) as T;
}

export async function createPlayground(): Promise<PlaygroundSimulation> {
  if (active.active !== promoted.version
      || promoted.policy.path !== "policies/go1-walk-s0.json"
      || promoted.reflex.record !== "presets/m6-candidates-v1/seed0.json") {
    throw new Error("The promoted registry controller does not match the Playground assets.");
  }
  const [mj, xml, policy, candidate, meshes] = await Promise.all([
    loadMujoco({ locateFile: (file: string) => file.endsWith(".wasm") ? wasmUrl : file }),
    load(xmlUrl).then((response) => response.text()),
    checkedJson<PolicyDocument>(policyUrl, promoted.policy.sha256),
    checkedJson<ReflexDocument>(candidateUrl, promoted.reflex.record_sha256),
    Promise.all(Object.entries(MESHES).map(async ([file, url]) => {
      const bytes = new Uint8Array(await (await load(url)).arrayBuffer());
      return [`assets/${file}`, bytes] as const;
    })),
  ]);
  return createSimulation(mj, xml, meshes, policy, candidate);
}
