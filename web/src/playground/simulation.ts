import type { MainModule, MjData, MjModel, mjtObj } from "@mujoco/mujoco";
import type { ModelPayload } from "../api";
import { createActor, createReflex, type PolicyDocument, type ReflexDocument } from "./controller";

export type PlaygroundController = "v0" | "v1";

type Fall = {
  reason: "nonfinite_state" | "mujoco_warning" | "nonfoot_contact" | "tilt" | "low_height";
  time: number;
};

export interface PlaygroundSimulation {
  readonly model: ModelPayload;
  readonly time: number;
  readonly fall: Fall | null;
  reset(controller: PlaygroundController): void;
  getPoses(): { pos: Float64Array; quat: Float64Array; trunk: Float64Array };
  tick(): void;
  shove(direction: readonly [number, number], forceN?: number, durationS?: number): void;
  dispose(): void;
}

// The pinned walk.xml's collision defaults are the same ones selected by robustlab.physics.scene.
// Change explicit geoms before compilation so the broadphase inherits the new contact masks.
const CONTACT_GEOMS = /<geom\b[^<>]*\bclass="(?:collision|hip_(?:left|right)[123]|thigh[123]|calf1)"[^<>]*\/>/g;
const fallContact = (xml: string) => xml.replace(CONTACT_GEOMS, (geom) => geom.replace(/\s*\/>$/, ' conaffinity="1" />'));

const NATIVE_VERSION = "3.15.0";
const WALK_COMMAND = [1, 0, 0];
const MIN_HEIGHT = 0.18;
const MIN_UP_Z = Math.cos(Math.PI / 4);
const f32 = Math.fround;

function requiredId(mj: MainModule, model: MjModel, category: mjtObj, name: string): number {
  const id = mj.mj_name2id(model, category.value, name);
  if (id < 0) throw new Error(`The browser Go1 model is missing ${name}.`);
  return id;
}

function base64(values: Float32Array | Int32Array): string {
  const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  const chunks = [];
  for (let i = 0; i < bytes.length; i += 8192) {
    chunks.push(String.fromCharCode(...bytes.subarray(i, i + 8192)));
  }
  return btoa(chunks.join(""));
}

function buildVisuals(mj: MainModule, model: MjModel) {
  const obj = mj.mjtObj;
  const group: Int32Array = model.geom_group;
  const visuals = Array.from(group.keys()).filter((id) => group[id] === 2);
  const meshes: ModelPayload["meshes"] = {};
  const geomBodies: Int32Array = model.geom_bodyid;
  const geomMeshes: Int32Array = model.geom_dataid;
  const vertices: Float32Array = model.mesh_vert;
  const faces: Int32Array = model.mesh_face;
  const geomColors: Float32Array = model.geom_rgba;
  const geoms = visuals.map((id) => {
    const meshId = geomMeshes[id];
    const mesh = mj.mj_id2name(model, obj.mjOBJ_MESH.value, meshId);
    if (!(mesh in meshes)) {
      const v = Number(model.mesh_vertadr[meshId]) * 3;
      const f = Number(model.mesh_faceadr[meshId]) * 3;
      const n_vertices = Number(model.mesh_vertnum[meshId]);
      const n_faces = Number(model.mesh_facenum[meshId]);
      meshes[mesh] = {
        vertices: base64(vertices.subarray(v, v + n_vertices * 3)),
        faces: base64(faces.subarray(f, f + n_faces * 3)),
        n_vertices, n_faces,
      };
    }
    return {
      mesh,
      body: mj.mj_id2name(model, obj.mjOBJ_BODY.value, geomBodies[id]),
      rgba: Array.from(geomColors.subarray(id * 4, id * 4 + 4)),
    };
  });
  return { visuals, payload: { geoms, meshes } };
}

function fallMonitor(model: MjModel, data: MjData, floor: number, feet: number[], dt: number) {
  const type: Int32Array = model.geom_contype;
  const affinity: Int32Array = model.geom_conaffinity;
  const body: Int32Array = model.geom_bodyid;
  const nonfoot = Array.from(body, (id, i) => id !== 0 && !feet.includes(i) &&
    Boolean((type[i] & affinity[floor]) | (affinity[i] & type[floor])));
  // The 3.15.0 binding returns MjData's own warning vector. MjData releases it.
  const warnings = data.warning;
  return {
    nonfoot,
    check(step: number): Fall | null {
      // Contacts are stamped at the start of the step, one state earlier than qpos/qvel.
      if (data.ncon) {
        const contacts = data.contact;
        try {
          for (let i = 0; i < data.ncon; i++) {
            const contact = contacts.get(i)!;
            try {
              const other = contact.geom1 === floor ? contact.geom2 : (contact.geom2 === floor ? contact.geom1 : -1);
              if (nonfoot[other] && contact.dist <= 0) return { reason: "nonfoot_contact", time: (step - 1) * dt };
            } finally {
              contact.delete();
            }
          }
        } finally {
          contacts.delete();
        }
      }
      const qpos: Float64Array = data.qpos;
      const qvel: Float64Array = data.qvel;
      const qacc: Float64Array = data.qacc;
      const time = step * dt;
      if (!qpos.every(Number.isFinite) || !qvel.every(Number.isFinite) || !qacc.every(Number.isFinite)) {
        return { reason: "nonfinite_state", time };
      }
      for (let i = 0; i < warnings.size(); i++) {
        const warning = warnings.get(i)!;
        try {
          if (warning.number) return { reason: "mujoco_warning", time };
        } finally {
          warning.delete();
        }
      }
      const [w, x, y, z] = qpos.subarray(3, 7);
      const norm = w * w + x * x + y * y + z * z;
      if (!(norm > 0 && 1 - 2 * (x * x + y * y) / norm >= MIN_UP_Z)) return { reason: "tilt", time };
      if (qpos[2] < MIN_HEIGHT) return { reason: "low_height", time };
      return null;
    },
  };
}

function assembleSimulation(mj: MainModule, model: MjModel, data: MjData, policy: PolicyDocument, candidate: ReflexDocument) {
  const actor = createActor(policy);
  const reflex = createReflex(policy, candidate);
  const obj = mj.mjtObj;
  const sensorAddress = (name: string) => Number(model.sensor_adr[requiredId(mj, model, obj.mjOBJ_SENSOR, name)]);
  const linearVelocity = sensorAddress(policy.sensors.local_linvel);
  const gyro = sensorAddress(policy.sensors.gyro);
  const imu = requiredId(mj, model, obj.mjOBJ_SITE, policy.sensors.gravity_site) * 9;
  const floor = requiredId(mj, model, obj.mjOBJ_GEOM, policy.floor_geom);
  const feet = policy.feet_geoms.map((name) => requiredId(mj, model, obj.mjOBJ_GEOM, name));
  const forceAddress = requiredId(mj, model, obj.mjOBJ_BODY, policy.force_body) * 6;
  const dt = policy.simulation_dt;
  const steps = policy.n_substeps;
  if (steps !== 5 || dt !== 0.004 || policy.control_dt !== dt * steps
      || model.nq !== 19 || model.nv !== 18 || model.nu !== 12) {
    throw new Error("The Go1 model and walking policy have incompatible simulation dimensions.");
  }

  const { visuals, payload } = buildVisuals(mj, model);
  const monitor = fallMonitor(model, data, floor, feet, dt);
  const defaults = Float32Array.from(policy.default_pose);
  const observation = new Float32Array(48);
  const action = new Float32Array(12);
  const lastAction = new Float32Array(12);
  const pos = new Float64Array(visuals.length * 3);
  const quat = new Float64Array(visuals.length * 4);
  const trunk = new Float64Array(3);
  const geomQuat = new mj.DoubleBuffer(4);
  let controller: PlaygroundController = "v0";
  let step = 0;
  let fall: Fall | null = null;
  let pulse: { x: number; y: number; ends: number } | null = null;
  let disposed = false;

  function observe() {
    const sensor: Float64Array = data.sensordata;
    const orientation: Float64Array = data.site_xmat;
    const qpos: Float64Array = data.qpos;
    const qvel: Float64Array = data.qvel;
    observation.set(sensor.subarray(linearVelocity, linearVelocity + 3), 0);
    observation.set(sensor.subarray(gyro, gyro + 3), 3);
    for (let i = 0; i < 3; i++) observation[6 + i] = -orientation[imu + 6 + i];
    for (let i = 0; i < defaults.length; i++) observation[9 + i] = qpos[7 + i] - defaults[i];
    observation.set(qvel.subarray(6), 21);
    observation.set(lastAction, 33);
    observation.set(WALK_COMMAND, 45);
  }

  const sim = {
    model: payload,
    observation,
    action,
    nonfoot: monitor.nonfoot,
    get time() { return step * dt; },
    get fall() { return fall; },
    reset(next: PlaygroundController) {
      controller = next;
      step = 0;
      fall = null;
      pulse = null;
      lastAction.fill(0);
      action.fill(0);
      reflex.reset();
      mj.mj_resetData(model, data);
      const qpos: Float64Array = data.qpos;
      qpos.set(policy.default_qpos);
      data.qvel.set(policy.default_qvel);
      data.ctrl.set(qpos.subarray(7));
      mj.mj_forward(model, data);
      observe();
    },
    getPoses() {
      // Inference already captured the post-step observation. Update transforms for the latest qpos.
      mj.mj_kinematics(model, data);
      const allPos: Float64Array = data.geom_xpos;
      const allMat: Float64Array = data.geom_xmat;
      for (const [index, id] of visuals.entries()) {
        pos.set(allPos.subarray(id * 3, id * 3 + 3), index * 3);
        mj.mju_mat2Quat(geomQuat, Array.from(allMat.subarray(id * 9, id * 9 + 9)));
        quat.set(geomQuat.GetView(), index * 4);
      }
      const qpos: Float64Array = data.qpos;
      trunk.set(qpos.subarray(0, 3));
      return { pos, quat, trunk };
    },
    tick() {
      if (fall) return;
      action.set(actor(observation));
      if (controller === "v1") reflex.add(observation, action);
      const ctrl: Float64Array = data.ctrl;
      for (let i = 0; i < action.length; i++) ctrl[i] = f32(defaults[i] + f32(policy.control.action_scale * action[i]));
      for (let i = 0; i < steps; i++) {
        const forces: Float64Array = data.xfrc_applied;
        forces.fill(0);
        if (pulse && step < pulse.ends) {
          forces[forceAddress] = pulse.x;
          forces[forceAddress + 1] = pulse.y;
        }
        mj.mj_step(model, data);
        step++;
        fall = monitor.check(step);
        if (fall) break;
      }
      observe();
      // Match EpisodeRunner: the next observation sees the previous tick's delayed action.
      lastAction.set(action);
    },
    shove([x, y]: readonly [number, number], forceN = 100, durationS = 0.1) {
      const length = Math.hypot(x, y);
      if (fall || !Number.isFinite(length) || length === 0 || !Number.isFinite(forceN)
          || !Number.isFinite(durationS) || forceN <= 0 || durationS <= 0) return;
      const force = Math.min(forceN, 150) / length;
      const durationSteps = Math.max(1, Math.round(Math.min(durationS, 0.5) / dt));
      pulse = { x: x * force, y: y * force, ends: step + durationSteps };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      geomQuat.delete();
      data.delete();
      model.delete();
    },
  };
  try {
    sim.reset("v0");
  } catch (error) {
    geomQuat.delete();
    throw error;
  }
  return sim;
}

export function createSimulation(
  mj: MainModule, xml: string, meshes: readonly (readonly [string, Uint8Array])[],
  policy: PolicyDocument, candidate: ReflexDocument,
) {
  if (mj.mj_versionString() !== NATIVE_VERSION) throw new Error("Unexpected browser MuJoCo version.");
  const files = new mj.MjVFS();
  let model: MjModel | undefined;
  let data: MjData | undefined;
  try {
    for (const [name, content] of meshes) files.addBuffer(name, content);
    model = mj.MjModel.from_xml_string(fallContact(xml), files);
    data = new mj.MjData(model);
    return assembleSimulation(mj, model, data, policy, candidate);
  } catch (error) {
    data?.delete();
    model?.delete();
    throw error;
  } finally {
    files.delete();
  }
}
