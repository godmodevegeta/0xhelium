import { useCallback, useEffect, useRef, useState } from "react";
import { ModeIntro } from "../components/Workspace";
import { createPlayground, type PlaygroundController, type PlaygroundSimulation } from "./engine";
import { mountPlaygroundStage, type ShoveDirection } from "./stage";

interface Props {
  onRecordedExample: () => void;
}

interface Runtime {
  simulation: PlaygroundSimulation;
  stage: ReturnType<typeof mountPlaygroundStage>;
}

const CONTROLLERS = [
  { key: "v0", label: "v0 baseline" },
  { key: "v1", label: "v1 promoted" },
] as const;

const SHOVES: { label: string; arrow: string; direction: ShoveDirection }[] = [
  { label: "Shove left", arrow: "←", direction: [0, 1] },
  { label: "Shove right", arrow: "→", direction: [0, -1] },
  { label: "Shove forward", arrow: "↑", direction: [1, 0] },
  { label: "Shove backward", arrow: "↓", direction: [-1, 0] },
];

const FALL_REASONS: Record<string, string> = {
  nonfoot_contact: "A part other than a foot hit the ground.",
  tilt: "The trunk tilted past 45°.",
  low_height: "The trunk dropped below 0.18 m.",
  nonfinite_state: "MuJoCo produced a non-finite state.",
  mujoco_warning: "MuJoCo reported an unstable state.",
};

const SHOVE_FORCE = 100;
const SHOVE_DURATION = 0.1;
const CONTROL_PERIOD = 0.02;

export default function Playground({ onRecordedExample }: Props) {
  const mountRef = useRef<HTMLDivElement>(null);
  const runtimeRef = useRef<Runtime | null>(null);
  const walkingRef = useRef(false);
  const [phase, setPhase] = useState<"loading" | "ready" | "failed">("loading");
  const [controller, setController] = useState<PlaygroundController>("v0");
  const [walking, setWalking] = useState(false);
  const [time, setTime] = useState(0);
  const [fall, setFall] = useState<PlaygroundSimulation["fall"]>(null);

  const shove = useCallback((direction: ShoveDirection) => {
    const runtime = runtimeRef.current;
    if (!runtime || !walkingRef.current || runtime.simulation.fall) return;
    runtime.simulation.shove(direction, SHOVE_FORCE, SHOVE_DURATION);
    runtime.stage.showShove(direction, runtime.simulation.time, SHOVE_DURATION);
  }, []);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;
    let active = true;
    let animation = 0;
    let elapsed = 0;
    let last = performance.now();
    let reported = 0;

    const dispose = () => {
      cancelAnimationFrame(animation);
      const runtime = runtimeRef.current;
      runtimeRef.current = null;
      walkingRef.current = false;
      runtime?.stage.dispose();
      runtime?.simulation.dispose();
    };

    const failed = () => {
      dispose();
      setWalking(false);
      setPhase("failed");
    };
    const onContextLost = () => { if (active && runtimeRef.current) failed(); };
    mount.addEventListener("webglcontextlost", onContextLost, true);

    const frame = (now: number) => {
      const runtime = runtimeRef.current;
      if (!runtime) return;
      const delta = (now - last) / 1000;
      last = now;
      if (walkingRef.current && !document.hidden) {
        const { simulation, stage } = runtime;
        try {
          elapsed += Math.min(delta, CONTROL_PERIOD * 4);
          if (elapsed >= CONTROL_PERIOD) {
            while (elapsed >= CONTROL_PERIOD && !simulation.fall) {
              simulation.tick();
              elapsed -= CONTROL_PERIOD;
            }
            const stopped = simulation.fall;
            if (stopped?.reason !== "nonfinite_state") stage.draw(simulation.getPoses(), simulation.time);
            if (stopped || Math.abs(simulation.time - reported) >= 0.1) {
              reported = simulation.time;
              setTime(reported);
            }
            if (stopped) {
              walkingRef.current = false;
              setWalking(false);
              setFall(stopped);
            }
          }
        } catch {
          failed();
          return;
        }
      } else {
        elapsed = 0;
      }
      animation = requestAnimationFrame(frame);
    };

    void createPlayground().then((simulation) => {
      if (!active) {
        simulation.dispose();
        return;
      }
      try {
        const stage = mountPlaygroundStage(mount, simulation.model, shove);
        runtimeRef.current = { simulation, stage };
        stage.draw(simulation.getPoses(), simulation.time);
        setPhase("ready");
        animation = requestAnimationFrame(frame);
      } catch {
        if (!runtimeRef.current) simulation.dispose();
        failed();
      }
    }).catch(() => { if (active) failed(); });

    return () => {
      active = false;
      mount.removeEventListener("webglcontextlost", onContextLost, true);
      dispose();
    };
  }, [shove]);

  const toggleWalk = () => {
    const simulation = runtimeRef.current?.simulation;
    if (!simulation || simulation.fall) return;
    walkingRef.current = !walkingRef.current;
    setWalking(walkingRef.current);
    setTime(simulation.time);
  };

  const reset = (next: PlaygroundController) => {
    const runtime = runtimeRef.current;
    if (!runtime) return;
    walkingRef.current = false;
    runtime.simulation.reset(next);
    runtime.stage.reset();
    runtime.stage.draw(runtime.simulation.getPoses(), runtime.simulation.time);
    setController(next);
    setWalking(false);
    setTime(0);
    setFall(null);
  };

  const ready = phase === "ready";
  const numerical = fall?.reason === "nonfinite_state" || fall?.reason === "mujoco_warning";
  const status = fall ? (numerical ? "Simulation stopped" : "Fell") : walking ? "Walking" : "Paused";
  return (
    <div className="hero playground">
      <section className="controls-col" aria-label="Playground controls">
        <div className="mode">
          <ModeIntro eyebrow="Playground · live physics" title="Shove the Go1 as it walks">
            <p>Start walking, then drag the robot or tap a shove button. Switch controllers to retry from the same pose.</p>
          </ModeIntro>
          <div className="group">
            <span className="group-label" id="playground-controller">Controller</span>
            <div className="segmented" role="group" aria-labelledby="playground-controller">
              {CONTROLLERS.map(({ key, label }) => (
                <button key={key} disabled={!ready} aria-pressed={controller === key}
                  onClick={() => { if (controller !== key) reset(key); }}>
                  {label}
                </button>
              ))}
            </div>
          </div>
          <div className="playground-actions">
            <button className="primary big" disabled={!ready || !!fall} onClick={toggleWalk}>
              {walking ? "Pause" : "Walk"}
            </button>
            <button disabled={!ready} onClick={() => reset(controller)}>Reset</button>
          </div>
          <div className="group">
            <span className="group-label" id="playground-shoves">Shove · {SHOVE_FORCE} N · {SHOVE_DURATION} s</span>
            <div className="playground-shoves" role="group" aria-labelledby="playground-shoves">
              {SHOVES.map(({ label, arrow, direction }) => (
                <button key={label} disabled={!ready || !walking} onClick={() => shove(direction)}>
                  <span aria-hidden="true">{arrow}</span> {label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>
      <section className="stage-col" aria-label="Live Go1 simulation">
        <div className="stage-card">
          <div className="stage-head">
            <div className="stage-title">
              <strong>Browser simulation</strong>
              <span className="xsmall muted">Go1 · MuJoCo · flat ground</span>
            </div>
            {ready && <span className="playground-time">{time.toFixed(2)} s</span>}
          </div>
          <div className="canvas playground-canvas" ref={mountRef}>
            {ready && (
              <div className="hud">
                <span role="status" className={`hud-chip playground-status${fall ? " source-warn" : walking ? " source-ok" : ""}`}>
                  {status}
                </span>
              </div>
            )}
            {phase === "loading" && <div className="playground-overlay" role="status"><span className="spinner" /> Loading live physics…</div>}
            {phase === "failed" && <div className="playground-overlay" role="status">Live physics couldn’t load.</div>}
          </div>
          {phase === "failed" && (
            <div className="playground-stage-footer">
              <button onClick={onRecordedExample}>Open hardening example</button>
            </div>
          )}
          {fall && (
            <div className="playground-stage-footer" role="status">
              <span>{FALL_REASONS[fall.reason] ?? "The simulation stopped."} Reset to try again.</span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
