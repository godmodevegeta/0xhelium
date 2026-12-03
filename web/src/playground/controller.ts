// Browser implementation of robustlab.policy.actor and robustlab.adapt.reflex for the pinned Go1.
const OBSERVATION_SIZE = 48;
const ACTION_SIZE = 12;
const f32 = Math.fround;

interface EncodedLayer {
  encoding: string;
  kernel: string;
  kernel_shape: [number, number];
  bias: string;
  bias_shape: [number];
}

export interface PolicyDocument {
  schema_version: number;
  policy: { obs_key: string; activation: string; kernel_layout: string; layers: EncodedLayer[] };
  normalizer: { mean: Record<string, number[]>; std: Record<string, number[]> };
  control: { action_scale: number };
  action_size: number;
  default_pose: number[];
  default_qpos: number[];
  default_qvel: number[];
  simulation_dt: number;
  control_dt: number;
  n_substeps: number;
  force_body: string;
  floor_geom: string;
  feet_geoms: string[];
  sensors: { local_linvel: string; gyro: string; gravity_site: string };
}

export interface ReflexDocument {
  calibration: { center: number[]; half_width: number[] };
  reflex: { vector: number[] };
}

function tensor(encoded: string, length: number): Float32Array {
  const raw = atob(encoded);
  if (raw.length !== length * 4) throw new Error("The Go1 policy tensor has the wrong size.");
  const bytes = Uint8Array.from(raw, (value) => value.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Float32Array.from({ length }, (_, i) => view.getFloat32(i * 4, true));
}

export function createActor(policy: PolicyDocument) {
  const document = policy.policy;
  if (policy.schema_version !== 1 || policy.action_size !== ACTION_SIZE
      || !["swish", "silu"].includes(document.activation) || document.kernel_layout !== "input_output"
      || document.layers.length < 2) {
    throw new Error("The Go1 policy format is unsupported.");
  }
  const mean = Float32Array.from(policy.normalizer.mean[document.obs_key]);
  const std = Float32Array.from(policy.normalizer.std[document.obs_key]);
  if (mean.length !== OBSERVATION_SIZE || std.length !== OBSERVATION_SIZE || std.some((x) => !(x > 0))) {
    throw new Error("The Go1 observation normalizer is unsupported.");
  }
  let width = OBSERVATION_SIZE;
  const layers = document.layers.map((layer, index) => {
    const [rows, columns] = layer.kernel_shape;
    const last = index === document.layers.length - 1;
    if (layer.encoding !== "base64-f32-le" || rows !== width || layer.bias_shape[0] !== columns
        || (last && columns !== ACTION_SIZE * 2)) {
      throw new Error("The Go1 policy layer dimensions are incompatible.");
    }
    width = columns;
    return {
      columns, last, weights: tensor(layer.kernel, rows * columns), bias: tensor(layer.bias, columns),
      output: new Float32Array(last ? ACTION_SIZE : columns),
    };
  });
  const normalized = new Float32Array(OBSERVATION_SIZE);
  return (observation: Float32Array): Float32Array => {
    for (let i = 0; i < observation.length; i++) {
      normalized[i] = f32(f32(observation[i] - mean[i]) / std[i]);
    }
    let input = normalized;
    for (const { columns, last, weights, bias, output } of layers) {
      for (let j = 0; j < output.length; j++) {
        let dot = 0;
        for (let i = 0; i < input.length; i++) dot += input[i] * weights[i * columns + j];
        const value = f32(f32(dot) + bias[j]);
        output[j] = last ? Math.tanh(value) : value / (1 + Math.exp(-value));
      }
      input = output;
    }
    return input;
  };
}

const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value));

export function createReflex(policy: PolicyDocument, candidate: ReflexDocument) {
  const gains = candidate.reflex.vector;
  const { center, half_width: halfWidth } = candidate.calibration;
  if (gains.length !== 10 || center.length !== 5 || halfWidth.length !== 5
      || halfWidth.some((x) => !(x > 0))) {
    throw new Error("The promoted Go1 reflex has an incompatible calibration.");
  }
  const bases = policy.feet_geoms.flatMap((foot) => {
    const left = foot[1] === "L" ? 1 : -1;
    const front = foot[0] === "F" ? 1 : -1;
    return [0, f32(-0.534), 1].map((extension, joint) => [
      joint === 0 ? 1 : 0, left * extension, front * extension,
    ]);
  });
  const deviations = new Float64Array(5);
  const residual = new Float32Array(ACTION_SIZE);
  return {
    reset: () => residual.fill(0),
    add(observation: Float32Array, action: Float32Array) {
      deviations[0] = observation[6] - center[0];
      deviations[1] = observation[7] - center[1];
      deviations[2] = observation[3] - center[2];
      deviations[3] = observation[4] - center[3];
      deviations[4] = observation[1] - observation[46] - center[4];
      if (!deviations.every(Number.isFinite)) {
        residual.fill(0);
        return;
      }
      const [gx, gy, wx, wy, lateral] = deviations;
      const magnitude = Math.max(...deviations.map((d, i) => Math.abs(d) / halfWidth[i]));
      const t = clamp((magnitude - 1 - gains[7]) / (0.25 + gains[8]), 0, 1);
      const amplitude = gains[9] * t * t * (3 - 2 * t);
      const shift = Math.tanh(gains[0] * lateral + gains[1] * gy + gains[2] * wx);
      const roll = Math.tanh(gains[3] * gy + gains[4] * wx);
      const pitch = Math.tanh(gains[5] * gx + gains[6] * wy);
      for (let i = 0; i < action.length; i++) {
        const [shiftBasis, rollBasis, pitchBasis] = bases[i];
        const target = clamp(amplitude * (shift * shiftBasis + roll * rollBasis + pitch * pitchBasis), -0.3, 0.3);
        residual[i] = clamp(residual[i] + clamp(target - residual[i], -0.05, 0.05), -0.3, 0.3);
        action[i] = clamp(action[i] + residual[i], -1, 1);
      }
    },
  };
}
