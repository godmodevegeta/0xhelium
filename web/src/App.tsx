import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  api,
  BASELINE_VERSION,
  COLORS,
  controllerName,
  type ControllersInfo,
  gateApi,
  hardeningApi,
  type DiscoveryInfo,
  type GateInfo,
  type HardeningInfo,
  type HiddenPhase as HiddenPhaseData,
  type LiveStress as LiveStressData,
  type ModelPayload,
  type Replay,
  type ScenarioConfig,
} from "./api";
import { Discovery } from "./components/Discovery";
import { HARDENING_SAMPLE_EPISODE, Hardening } from "./components/Hardening";
import { LiveStress } from "./components/LiveStress";
import { ReplayStage } from "./components/ReplayStage";
import { Results } from "./components/Results";
import { ScenarioDesigner } from "./components/ScenarioDesigner";
import { ControllerContext, JobContext, ModeContext } from "./components/Workspace";
import { directionWord, evidenceText, outcomeText, robotNames, sourceInfo } from "./replayInfo";

const Playground = lazy(() => import("./playground/Playground"));

type Tab = "designer" | "live" | "discovery" | "hardening" | "results" | "playground";
const TABS: { key: Tab; label: string; aliases: string[] }[] = [
  { key: "designer", label: "Design scenario", aliases: ["design", "designer"] },
  { key: "live", label: "Stress test", aliases: ["stress", "live"] },
  { key: "discovery", label: "Discover failure", aliases: ["discover", "discovery"] },
  { key: "hardening", label: "Harden controller", aliases: ["harden", "hardening"] },
  { key: "results", label: "Results", aliases: ["results", "hidden"] },
  { key: "playground", label: "Playground", aliases: ["playground"] },
];
const REPLAY_QUERY_KEYS = ["replay", "scenario_replay", "run", "dreplay", "hrun", "hreplay", "greplay", "frame"];
const EMPTY_STAGE: Record<Exclude<Tab, "playground">, string> = {
  designer: "Run a scenario to see its 3D replay here.",
  live: "Run a stress test or choose a trial to replay.",
  discovery: "Run discovery or choose a recorded failure to replay.",
  hardening: "Choose an episode to replay the controller comparison.",
  results: "Choose a recorded result to replay.",
};

export type ShowReplay = (key: string, title: string, load: () => Promise<Replay>) => Promise<void>;
interface Current {
  data: Replay;
  title: string;
  sample: boolean;
  startFrame: number | null;
}

interface StageState {
  tab: Tab;
  current: Current | null;
  pending: { key: string; title: string } | null;
  error: string | null;
}

interface StageVisit {
  tab: Tab;
  open: boolean;
  request: number;
  frame: number | null;
}

function tabFromLocation(params: URLSearchParams): Tab {
  const requested = params.get("tab");
  const tab = TABS.find((t) => requested !== null && t.aliases.includes(requested))?.key;
  if (tab) return tab;
  if (params.has("hreplay") || params.has("hrun")) return "hardening";
  if (params.has("greplay") || params.has("replay")) return "results";
  if (params.get("run")?.startsWith("ls-")) return "live";
  if (params.get("run")?.startsWith("ds-")) return "discovery";
  return "designer";
}

export function App() {
  const params = new URLSearchParams(window.location.search);
  const [selectedTab, setTab] = useState<Tab>(() => tabFromLocation(params));
  const [model, setModel] = useState<ModelPayload | null>(null);
  const [hidden, setHidden] = useState<HiddenPhaseData | null>(null);
  const [live, setLive] = useState<LiveStressData | null>(null);
  const [discovery, setDiscovery] = useState<DiscoveryInfo | null>(null);
  const [designer, setDesigner] = useState<ScenarioConfig | null>(null);
  const demoMode = designer?.demo_mode === true;
  const tabs = demoMode ? TABS.filter((t) => t.key !== "live" && t.key !== "discovery") : TABS;
  const tab = tabs.some((t) => t.key === selectedTab) ? selectedTab : "designer";
  const tabLabel = (key: Tab) => demoMode && key === "hardening"
    ? "Hardening example" : TABS.find((t) => t.key === key)!.label;
  const [hardening, setHardening] = useState<HardeningInfo | null>(null);
  const [gate, setGate] = useState<GateInfo | null>(null);
  const [controllers, setControllers] = useState<ControllersInfo | null>(null);
  const [controller, setController] = useState<string>(() => {
    const v = params.get("controller");
    return v && /^v\d{1,3}-[A-Za-z0-9._-]{1,48}$/.test(v) ? v : BASELINE_VERSION;
  });
  const [stage, setStage] = useState<StageState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [details, setDetails] = useState<HTMLElement | null>(null);
  const [jobs, setJobs] = useState<Record<string, string>>({});
  const stageRef = useRef<HTMLElement>(null);
  const visitRef = useRef<StageVisit | null>(null);
  const modelRequest = useRef<Promise<ModelPayload> | null>(null);

  useLayoutEffect(() => {
    const rawFrame = new URLSearchParams(window.location.search).get("frame");
    const parsed = rawFrame !== null && /^\d+$/.test(rawFrame) ? Number(rawFrame) : NaN;
    const visit = { tab, open: true, request: 0, frame: Number.isSafeInteger(parsed) ? parsed : null };
    visitRef.current = visit;
    setStage(null);
    return () => { visit.open = false; };
  }, [tab]);

  const reportJob = useCallback((mode: string, label: string | null) => {
    setJobs((prev) => {
      if (label === null) {
        if (!(mode in prev)) return prev;
        const next = { ...prev };
        delete next[mode];
        return next;
      }
      return prev[mode] === label ? prev : { ...prev, [mode]: label };
    });
  }, []);

  const refreshLive = useCallback(() => { api.liveStress().then(setLive).catch((e) => setError(String(e))); }, []);
  const refreshDiscovery = useCallback(() => { api.discoveryInfo().then(setDiscovery).catch((e) => setError(String(e))); }, []);
  const refreshDesigner = useCallback(() => { api.scenarioConfig().then(setDesigner).catch((e) => setError(String(e))); }, []);
  const refreshHardening = useCallback(() => { hardeningApi.info().then(setHardening).catch((e) => setError(String(e))); }, []);

  const ensureModel = useCallback(() => {
    modelRequest.current ??= api.model().then((value) => {
      setModel(value);
      return value;
    }).catch((e) => {
      modelRequest.current = null;
      throw e;
    });
    return modelRequest.current;
  }, []);

  const showInTab = useCallback(async (owner: Tab, key: string, title: string, load: () => Promise<Replay>, scroll = true) => {
    const visit = visitRef.current;
    if (!visit?.open || visit.tab !== owner) return;
    const request = ++visit.request;
    const startFrame = visit.frame;
    visit.frame = null;
    const isCurrent = () => visit.open && visit.request === request;
    setStage((previous) => ({ tab: owner, current: previous?.tab === owner ? previous.current : null, pending: { key, title }, error: null }));
    try {
      const [data] = await Promise.all([load(), ensureModel()]);
      if (!isCurrent()) return;
      setStage({ tab: owner, current: { data, title, sample: false, startFrame }, pending: null, error: null });
      const element = stageRef.current;
      if (scroll && element && element.getBoundingClientRect().top < 0) element.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      if (isCurrent()) setStage((previous) => previous ? { ...previous, pending: null, error: `${title}: ${String(e)}` } : null);
    }
  }, [ensureModel]);

  const showHardening: ShowReplay = useCallback((key, title, load) => showInTab("hardening", key, title, load), [showInTab]);
  const showResults: ShowReplay = useCallback((key, title, load) => showInTab("results", key, title, load), [showInTab]);

  const replayHidden = useCallback(
    (substep: number, scroll = true) => showInTab("results", `hidden/${substep}`, `Recorded sweep · 100 N shove at ${(substep * 0.004).toFixed(3)} s`, () => api.hiddenReplay(substep), scroll),
    [showInTab],
  );
  const replayScenario = useCallback(
    (runId: string, trial: number, ghost: "primary" | "matched" | "original", title: string, owner: Tab = "designer", scroll = true) =>
      showInTab(owner, `scenario/${runId}/${trial}/${ghost}`, title, () => api.scenarioReplay(runId, trial, ghost), scroll),
    [showInTab],
  );
  const replayLive = useCallback(
    (runId: string, trial: number, owner: Tab = "live") => showInTab(owner, `${runId}/${trial}`, `Stress test · run ${runId} · trial ${trial}`, () => api.runReplay(runId, trial)),
    [showInTab],
  );
  const replayDiscovery = useCallback(
    (runId: string, which: "final" | "search", owner: Tab = "discovery") =>
      showInTab(owner, `discovery/${runId}/${which}`, `Discovered failure · ${runId}${which === "search" ? " · before shrinking" : ""}`, () => api.discoveryReplay(runId, which)),
    [showInTab],
  );

  useEffect(() => {
    api.hiddenPhase().then(setHidden).catch((e) => setError(String(e)));
    refreshLive();
    refreshDiscovery();
    refreshDesigner();
    refreshHardening();
    gateApi.info().then(setGate).catch((e) => setError(String(e)));
    api.controllers()
      .then((c) => {
        setControllers(c);
        setController((cur) => (c.controllers.some((x) => x.version === cur) ? cur : c.default));
      })
      .catch((e) => setError(String(e)));
  }, [refreshLive, refreshDiscovery, refreshDesigner, refreshHardening]);

  useEffect(() => {
    const visit = visitRef.current;
    if (!visit || visit.request !== 0) return;
    const link = new URLSearchParams(window.location.search);
    if (tab === "designer") {
      const sr = link.get("scenario_replay")?.match(/^(sc-\d{8}T\d{6}Z-[0-9a-f]{8}):(\d{1,2}):(primary|matched|original)$/);
      if (sr) void replayScenario(sr[1], Number(sr[2]), sr[3] as "primary" | "matched" | "original", `Scenario run ${sr[1]} · trial ${sr[2]} · ghost ${sr[3]}`, tab, false);
    } else if (tab === "hardening") {
      const hr = link.get("hreplay")?.match(/^(preset-v1|hd-\d{8}T\d{6}Z-\d{1,20}):([A-Za-z0-9._-]{1,64}):(baseline|matched)$/);
      const key = hr?.[1] ?? hardening?.preset?.key;
      const episode = hr?.[2] ?? HARDENING_SAMPLE_EPISODE;
      const ghost = hr?.[3] === "matched" ? "matched" : "baseline";
      if (key) void showInTab(tab, `hardening/${key}/${episode}/${ghost}`, `Hardening · ${episode} · ${ghost === "baseline" ? "candidate vs frozen baseline" : "candidate vs no-shove baseline"}`, () => hardeningApi.replay(key, episode, ghost), false);
    } else if (tab === "results") {
      const gr = link.get("greplay")?.match(/^(cand-[0-9a-f]{12}):([A-Za-z0-9._-]{1,64}):(baseline|matched)$/);
      const substep = link.get("replay");
      if (gr) {
        const ghost = gr[3] === "matched" ? "matched" : "baseline";
        void showInTab(tab, `gate/${gr[1]}/${gr[2]}/${ghost}`, `Gate · ${gr[2]} · candidate ${gr[1].slice(5, 13)} vs baseline`, () => gateApi.replay(gr[1], gr[2], ghost), false);
      } else if (substep !== null && /^\d+$/.test(substep)) {
        void replayHidden(Number(substep), false);
      } else if (gate?.available && gate.decision && gate.holdout?.length) {
        const candidate = gate.decision.candidate_id;
        const episode = gate.holdout.find((row) => row.episode.id === "lt-m4-cmaes-s7")?.episode.id ?? gate.holdout[0].episode.id;
        void showInTab(tab, `gate/${candidate}/${episode}/baseline`, `Gate · ${episode} · candidate ${candidate.slice(5, 13)} vs baseline`, () => gateApi.replay(candidate, episode), false);
      } else if (gate && !gate.available && hidden) {
        void replayHidden(hidden.verified_failure_substep, false);
      }
    }
  }, [tab, gate, hardening?.preset, hidden, replayHidden, replayScenario, showInTab]);

  const navRef = useRef<HTMLElement>(null);
  useEffect(() => {
    // Keep the active tab visible when the navigation scrolls horizontally (narrow screens).
    const nav = navRef.current;
    const active = nav?.querySelector<HTMLElement>('[aria-current="page"]');
    if (nav && active) nav.scrollTo({ left: active.offsetLeft - (nav.clientWidth - active.offsetWidth) / 2, behavior: "smooth" });
  }, [tab]);
  const activeStage = stage?.tab === tab ? stage : null;
  const replay = activeStage?.current ?? null;
  const loadingKey = activeStage?.pending?.key ?? null;
  const hiddenLoading = loadingKey?.startsWith("hidden/") ? Number(loadingKey.split("/")[1]) : null;
  const slot = (key: Tab) => ({ key, active: tab === key, details });
  const busy = activeStage?.pending ? `${activeStage.pending.title} · simulating on the server` : jobs[tab] ? `${jobs[tab]} running` : null;
  const selectTab = (key: Tab) => {
    if (key === tab) return;
    const url = new URL(window.location.href);
    url.searchParams.set("tab", TABS.find((t) => t.key === key)!.aliases[0]);
    for (const q of REPLAY_QUERY_KEYS) url.searchParams.delete(q);
    window.history.replaceState(null, "", url);
    setTab(key);
  };

  const selectController = useCallback((version: string) => {
    setController(version);
    const url = new URL(window.location.href);
    if (version === BASELINE_VERSION) url.searchParams.delete("controller");
    else url.searchParams.set("controller", version);
    window.history.replaceState(null, "", url);
  }, []);

  return (
    <ControllerContext.Provider value={{ info: controllers, selected: controller, select: selectController }}>
    <JobContext.Provider value={reportJob}>
      <div className="shell">
        <header className="topbar">
          <div className="topbar-inner">
            <div className="brand">
              <h1>Robustness Studio</h1>
              <span className="tag">Go1 walking policy · {tab === "playground" ? "MuJoCo in your browser" : "native MuJoCo on the server"}</span>
            </div>
            <div className="nav-scroller">
              <nav className="nav" aria-label="Modes" ref={navRef}>
                {tabs.map((t) => (
                  <button key={t.key} aria-current={tab === t.key ? "page" : undefined} onClick={() => selectTab(t.key)}>
                    {tabLabel(t.key)}
                    {jobs[t.key] && <span className="dot" style={{ background: "var(--accent)", marginLeft: 6 }} aria-label="running" />}
                  </button>
                ))}
              </nav>
            </div>
          </div>
        </header>
        <main className="page">
          {error && <div className="banner error">{error}</div>}
          <div className="hero" hidden={tab === "playground"}>
            <section className="controls-col" aria-label="Experiment controls">
              <ModeContext.Provider value={slot("designer")}>
                <div hidden={tab !== "designer"}>
                  {designer ? <ScenarioDesigner config={designer} onReplay={replayScenario} onRefresh={refreshDesigner} replaying={loadingKey} /> : <p className="muted">Loading…</p>}
                </div>
              </ModeContext.Provider>
              <ModeContext.Provider value={slot("live")}>
                <div hidden={tab !== "live"}>
                  {live ? <LiveStress data={live} onReplay={replayLive} onRefresh={refreshLive} replaying={loadingKey} /> : <p className="muted">Loading…</p>}
                </div>
              </ModeContext.Provider>
              <ModeContext.Provider value={slot("discovery")}>
                <div hidden={tab !== "discovery"}>
                  {discovery ? <Discovery info={discovery} onReplay={replayDiscovery} onRefresh={refreshDiscovery} replaying={loadingKey} /> : <p className="muted">Loading…</p>}
                </div>
              </ModeContext.Provider>
              <ModeContext.Provider value={slot("hardening")}>
                <div hidden={tab !== "hardening"}>
                  {hardening ? <Hardening info={hardening} gate={gate} show={showHardening} onRefresh={refreshHardening} replaying={loadingKey} liveEnabled={!demoMode} /> : <p className="muted">Loading…</p>}
                </div>
              </ModeContext.Provider>
              <ModeContext.Provider value={slot("results")}>
                <div hidden={tab !== "results"}>
                  {hidden ? (
                    <Results hidden={hidden} live={live} discovery={discovery} designer={designer} hardening={hardening} gate={gate}
                      onHidden={replayHidden}
                      onLive={(runId, trial) => replayLive(runId, trial, "results")}
                      onDiscovery={(runId, which) => replayDiscovery(runId, which, "results")}
                      onScenario={(runId, trial, ghost, title) => replayScenario(runId, trial, ghost, title, "results")}
                      show={showResults}
                      replaying={loadingKey} hiddenLoading={hiddenLoading} />
                  ) : <p className="muted">Loading…</p>}
                </div>
              </ModeContext.Provider>
            </section>
            <section className="stage-col" ref={stageRef} aria-label="3D replay">
              {tab !== "playground" && <ReplayStage key={tab} model={replay ? model : null} current={replay} busy={busy}
                error={activeStage?.error ?? null} emptyMessage={EMPTY_STAGE[tab]} />}
            </section>
          </div>
          {tab === "playground" && (
            <Suspense fallback={<p className="muted" role="status">Loading Playground…</p>}>
              <Playground onRecordedExample={() => selectTab("hardening")} />
            </Suspense>
          )}
          {replay && <SummaryStrip current={replay} />}
          <section className="evidence-section" id="evidence" aria-label="Detailed evidence" hidden={tab === "playground"}>
            <div className="evidence-head">
              <h2>Evidence · {tabLabel(tab)}</h2>
              <span className="muted small">Recorded measurements, provenance and reproduce commands</span>
            </div>
            <div className="evidence-body" ref={setDetails} />
          </section>
        </main>
        <footer>
          Simulation results only: one simulator, an idealized trunk force, flat ground with a uniform friction coefficient, a rigid welded
          payload box. No claim about the real robot or about conditions other than the ones listed. Stress, Discover and Design evaluate the
          frozen baseline (v0). A hardening run only produces a candidate; the pre-registered regression gate (gate-v1) alone moves the policy
          registry pointer.
        </footer>
      </div>
    </JobContext.Provider>
    </ControllerContext.Provider>
  );
}

function SummaryStrip({ current }: { current: Current }) {
  const r = current.data;
  const names = robotNames(r);
  const src = sourceInfo(r, current.sample);
  const main = r.cases.attacked.outcome;
  const ghost = r.cases.nominal.outcome;
  return (
    <div className="summary-strip" aria-label="What happened">
      <span className="item"><strong>{current.title}</strong></span>
      {r.push && <span className="item">shove <strong>{r.push.force_n.toFixed(0)} N</strong> {directionWord(r.push.world_force_n)} · {r.push.start_s.toFixed(3)}–{r.push.end_s.toFixed(3)} s</span>}
      <span className="item"><span className="dot" style={{ background: COLORS[main.outcome] }} />{names.main}: <strong>{outcomeText(main)}</strong></span>
      <span className="item"><span className="dot" style={{ background: COLORS[ghost.outcome] }} />{names.ghost}: <strong>{outcomeText(ghost)}</strong></span>
      <span className="item">{src.text}</span>
      {r.controller && <span className="item">controller: <strong>{controllerName(r.controller.version)}</strong></span>}
      {evidenceText(r) && <span className="item">{evidenceText(r)}</span>}
      <span className="spacer" />
      <a href="#evidence" className="small">Evidence ↓</a>
    </div>
  );
}
