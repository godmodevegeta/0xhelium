import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "vite";
import loadMujoco from "@mujoco/mujoco";

const asset = (name) => new URL(`../../${name}`, import.meta.url);
const files = ["calf", "hip", "thigh", "thigh_mirror", "trunk"];
const [fixture, xml, policy, candidate, mj] = await Promise.all([
  Array.fromAsync(process.stdin).then((parts) => JSON.parse(Buffer.concat(parts))),
  readFile(asset("assets/go1/walk.xml"), "utf8"),
  readFile(asset("policies/go1-walk-s0.json"), "utf8").then(JSON.parse),
  readFile(asset("presets/m6-candidates-v1/seed0.json"), "utf8").then(JSON.parse),
  loadMujoco(),
]);
const meshes = await Promise.all(files.map(async (name) => [
  `assets/${name}.stl`, new Uint8Array(await readFile(asset(`assets/go1/assets/${name}.stl`))),
]));
const server = await createServer({
  server: { middlewareMode: true, watch: null, hmr: false },
  optimizeDeps: { noDiscovery: true, include: [] },
  appType: "custom",
});
const maxDifference = (a, b) => Math.max(...a.map((value, index) => Math.abs(value - b[index])));
try {
  const { createSimulation } = await server.ssrLoadModule("/src/playground/simulation.ts");
  const sim = createSimulation(mj, xml, meshes, policy, candidate);
  try {
    assert.deepEqual(sim.nonfoot, fixture.nonfoot, "floor contact mask");
    for (const trial of fixture.trials) {
      sim.reset(trial.controller);
      assert.equal(sim.time, 0);
      assert.equal(sim.fall, null);
      for (let tick = 0; tick < 250 && !sim.fall; tick++) {
        const reference = trial.vectors.find((point) => point.tick === tick);
        if (tick === 100 && trial.attack) sim.shove([0, -1]);
        if (reference) assert(maxDifference(sim.observation, reference.obs) < (tick < 5 ? 2e-4 : 0.15), `${trial.controller} observation tick ${tick}`);
        sim.tick();
        if (reference) assert(maxDifference(sim.action, reference.action) < (tick < 5 ? 2e-4 : 0.15), `${trial.controller} action tick ${tick}`);
      }
      assert.equal(sim.fall?.reason ?? null, trial.fall?.reason ?? null, `${trial.controller}, shove=${trial.attack}`);
      if (trial.fall) assert(Math.abs(sim.fall.time - trial.fall.time) < 0.1);
      else assert(Math.abs(sim.getPoses().trunk[0] - trial.forward_m) < 0.35);
    }
    console.log("Browser MuJoCo matches four native v0/v1 walking and shove cases.");
  } finally {
    sim.dispose();
  }
} finally {
  await server.close();
}
