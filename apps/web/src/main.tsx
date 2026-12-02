import React, { useEffect, useState, lazy, Suspense } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AudioLines,
  BookOpen,
  Boxes,
  ChartColumn,
  Check,
  ChevronRight,
  Cpu,
  Database,
  Download,
  FlaskConical,
  FolderUp,
  Grid2X2,
  Layers,
  ListChecks,
  Menu,
  Microscope,
  Play,
  Settings2,
  SlidersHorizontal,
} from "lucide-react";
import {
  api,
  compatible,
  defaults,
  download,
  labels,
  motor,
  pct,
  readState,
  store,
} from "./core";
import "./style.css";
import Accuracy from "./Accuracy";
const Trace = lazy(() => import("./Trace"));
const nav = [
  ["Overview", Grid2X2],
  ["Upload", FolderUp],
  ["Signal explorer", AudioLines],
  ["Preprocessing", SlidersHorizontal],
  ["Models", Boxes],
  ["Results", ListChecks],
  ["Accuracy", Activity],
  ["Comparison", ChartColumn],
  ["Evaluation", Microscope],
  ["Jobs", Layers],
  ["Dataset", Database],
  ["Methodology", BookOpen],
  ["Settings", Settings2],
] as const;
const descriptions = [
  "Motor imagery research workspace",
  "Import an annotated EDF recording",
  "Inspect multichannel electrical activity",
  "Inspect the signal processing pipeline",
  "Trained classifiers and model bundles",
  "Trial-level classifier output",
  "Measured performance by split, class and model",
  "Performance on identical held-out trials",
  "Subject-level analysis and evaluation exports",
  "Processing queue and execution history",
  "Recording inventory and trial annotations",
  "Experiment design and interpretation",
  "Workspace configuration and service status",
];
const date = (t: number) => (t ? new Date(t * 1000).toLocaleString() : "—");
export function Table({ heads, rows }: { heads: string[]; rows: any[][] }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {heads.map((x) => (
              <th key={x}>{x}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((v, j) => (
                <td key={j}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {!rows.length && <p className="empty">No entries yet.</p>}
    </div>
  );
}
function Panel({ title, children, extra }: any) {
  return (
    <section className="panel">
      <header>
        <h2>{title}</h2>
        {extra}
      </header>
      {children}
    </section>
  );
}
function Stat({ name, value }: any) {
  return (
    <div className="stat">
      <small>{name}</small>
      <strong>{value}</strong>
    </div>
  );
}
function Select({ title, value, set, items }: any) {
  return (
    <label>
      {title}
      <select
        aria-label={title}
        value={value}
        onChange={(e) => set(e.target.value)}
      >
        {items.map(([v, n]: any) => (
          <option key={v} value={v}>
            {n}
          </option>
        ))}
      </select>
    </label>
  );
}
function Num({ title, value, set, ...rest }: any) {
  return (
    <label>
      {title}
      <input
        type="number"
        value={value}
        onChange={(e) => set(Number(e.target.value))}
        {...rest}
      />
    </label>
  );
}
function Matrix({ m }: any) {
  const max = Math.max(...m.test.matrix.flat(), 1);
  return (
    <div>
      <small>Rows = annotation · columns = prediction</small>
      <Table
        heads={["Class", ...m.classes]}
        rows={m.test.matrix.map((r: any, i: number) => [
          m.classes[i],
          ...r.map((v: number) => (
            <span
              className="cell"
              style={{
                background:
                  "rgba(32,133,118," + (0.05 + (0.65 * v) / max) + ")",
              }}
            >
              {v}
            </span>
          )),
        ])}
      />
    </div>
  );
}
function App() {
  const [page, setPage] = useState(() =>
      location.hash === "#accuracy" ||
      location.pathname.toLowerCase().includes("neurofield-accuracy")
        ? "Accuracy"
        : "Overview",
    ),
    [real, setReal] = useState(false),
    [menu, setMenu] = useState(false),
    [demo, D] = useState<any>(null),
    [models, M] = useState<any[]>([]),
    [recs, R] = useState<any[]>([]),
    [jobs, J] = useState<any[]>([]),
    [health, H] = useState<any>({}),
    [err, E] = useState(""),
    [msg, S] = useState(""),
    [busy, B] = useState(false),
    [rid, RI] = useState(""),
    [mid, MI] = useState(""),
    [jid, JI] = useState(""),
    [start, T] = useState(0),
    [width, W] = useState(3),
    [channels, C] = useState(["C3", "CZ", "C4"]),
    [layer, L] = useState("Both"),
    [trace, V] = useState<any>(null),
    [cfg, G] = useState<any>(() => ({
      ...defaults,
      ...readState("nf.cfg", {}),
    })),
    [prep, P] = useState<any>(null),
    [progress, U] = useState(0),
    [metric, Metric] = useState("macro_f1");
  const rec = recs.find((x) => x.id === rid) || recs[0],
    model =
      models.find((x) => x.id === mid) ||
      models.find((x) => x.classes.length === 4 && x.version === "2.0") ||
      models.find((x) => x.classes.length === 4) ||
      models[0],
    job = jobs.find((x) => x.id === jid) || jobs[0],
    cohort = compatible(models, model);
  function go(p: string) {
    setPage(p);
    setMenu(false);
    E("");
    S("");
  }
  async function action(fn: () => Promise<any>) {
    B(true);
    E("");
    S("");
    try {
      await fn();
    } catch (e) {
      E(String(e instanceof Error ? e.message : e));
    } finally {
      B(false);
    }
  }
  useEffect(() => {
    import("./demo.json").then((x) => D(x.default));
  }, []);
  async function refresh() {
    const [rs, ms, js, h] = await Promise.all(
      ["recordings", "models", "jobs", "system"].map((x) => api(x)),
    );
    R(rs);
    M(ms);
    J(js);
    H(h);
  }
  useEffect(() => {
    let live = true;
    let timer: any;
    R([]);
    M([]);
    J([]);
    H({});
    RI("");
    MI("");
    JI("");
    P(null);
    E("");
    S("");
    if (real) {
      const update = async () => {
        try {
          const [rs, ms, js, h] = await Promise.all(
            ["recordings", "models", "jobs", "system"].map((x) => api(x)),
          );
          if (live) {
            R(rs);
            M(ms);
            J(js);
            H(h);
          }
        } catch {
          if (live) {
            H({ backend: "offline" });
            E(
              "Local API unavailable. Start FastAPI and open the Vite address.",
            );
          }
        }
      };
      update();
      timer = setInterval(update, 4500);
    } else if (demo) {
      R([demo.rec]);
      M(demo.models);
      J(readState("nf.jobs", []));
      H({ backend: "browser", worker: "recorded playback" });
    }
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [real, demo]);
  useEffect(() => {
    T(0);
    P(null);
    if (rec) {
      const pick = motor.filter((c) => rec.channels.includes(c));
      C(
        (pick.length ? pick : rec.channels).filter((c: string) =>
          ["C3", "CZ", "C4"].includes(c),
        ).length
          ? ["C3", "CZ", "C4"].filter((c) => rec.channels.includes(c))
          : [rec.channels[0]],
      );
    }
  }, [rec?.id]);
  useEffect(() => {
    let live = true;
    if (
      !rec ||
      !["Overview", "Signal explorer", "Preprocessing"].includes(page)
    )
      return;
    V(null);
    const codes =
      page === "Overview"
        ? ["C3", "CZ", "C4"].filter((c) => rec.channels.includes(c))
        : channels;
    if (!codes.length) return;
    const offset =
        page === "Overview"
          ? Math.min(8, Math.max(0, rec.duration - 3))
          : Math.min(start, Math.max(0, rec.duration - width)),
      span = page === "Overview" ? 3 : width;
    if (real) {
      api(
        "recordings/" +
          rec.id +
          "/preview?start=" +
          offset +
          "&seconds=" +
          span,
        { ...(page === "Preprocessing" ? cfg : defaults), channels: codes },
      )
        .then((x) => live && V(x))
        .catch((e) => live && E(e.message));
    } else if (demo) {
      const vals: any = { channels: codes, start: offset, rate: 160 };
      for (const key of ["raw", "filtered"]) {
        const s = atob(demo[key]),
          b = Uint8Array.from(s, (c) => c.charCodeAt(0)),
          a = new Int16Array(b.buffer);
        vals[key] = codes.map((c) => {
          let i =
            demo.channels.indexOf(c) * demo.length + Math.round(offset * 160);
          return Array.from(
            a.subarray(i, i + Math.round(span * 160)),
            (v) => v / 10,
          );
        });
      }
      V(vals);
    }
    return () => {
      live = false;
    };
  }, [real, rec?.id, channels, start, width, page, cfg, demo]);
  function toggle(v: boolean) {
    if (busy) return;
    if (v && location.protocol === "file:") {
      E(
        "To run live inference, launch Start-Neurofield.cmd after setup and open http://127.0.0.1:8000.",
      );
      return;
    }
    setReal(v);
  }
  const chooseRec = (
    <Select
      title="Recording"
      value={rec?.id || ""}
      set={RI}
      items={recs.map((r) => [r.id, r.name + " · " + r.id.slice(0, 7)])}
    />
  );
  const chooseModel = (
    <Select
      title="Model bundle"
      value={model?.id || ""}
      set={MI}
      items={models.map((m) => [
        m.id,
        m.name + " · " + m.classes.length + " classes · v" + m.version,
      ])}
    />
  );
  const showTrace = trace ? (
    <Suspense fallback={<p>Loading trace…</p>}>
      <Trace
        data={trace}
        channels={trace.channels}
        start={trace.start}
        rate={trace.rate}
        raw={layer !== "Filtered"}
        filtered={layer !== "Raw"}
      />
    </Suspense>
  ) : (
    <p className="empty">Load a recording to inspect its signals.</p>
  );
  async function classify() {
    await action(async () => {
      if (!rec || !model)
        throw Error("Select a recording and a trained model.");
      let id;
      if (real) {
        id = (await api("jobs", { recording: rec.id, model: model.id })).id;
        await refresh();
      } else {
        id = crypto.randomUUID();
        const t = Date.now() / 1000;
        const next = [
          {
            id,
            recording: rec.id,
            model: model.id,
            status: "succeeded",
            created: t,
            completed: t,
            progress: 100,
            result: demo.results[model.id],
            playback: true,
          },
          ...jobs,
        ].slice(0, 50);
        J(next);
        store("nf.jobs", next);
      }
      JI(id);
      go("Results");
    });
  }
  async function loadSample() {
    await action(async () => {
      if (real) {
        const r = await api("sample", {});
        await refresh();
        RI(r.id);
      } else RI(demo.rec.id);
      go("Signal explorer");
    });
  }
  async function upload(f: File) {
    await action(async () => {
      U(0);
      const r: any = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", "/api/recordings");
        xhr.upload.onprogress = (e) =>
          e.lengthComputable && U(Math.round((e.loaded / e.total) * 100));
        xhr.onload = () => {
          let j;
          try {
            j = JSON.parse(xhr.responseText);
          } catch {}
          xhr.status < 300
            ? resolve(j)
            : reject(Error(j?.detail || "Upload failed"));
        };
        xhr.onerror = () => reject(Error("API connection failed"));
        const fd = new FormData();
        fd.append("file", f);
        xhr.send(fd);
      });
      await refresh();
      RI(r.id);
      go("Signal explorer");
    });
  }
  const related = new Map<string, any>();
  for (const previous of jobs) {
    if (
      previous.status === "succeeded" &&
      previous.recording === job?.recording &&
      !related.has(previous.model)
    )
      related.set(previous.model, previous);
  }
  function textReport() {
    const m = model;
    const t = m.test;
    const lines = [
      "NEUROFIELD / EVALUATION REPORT",
      m.name + " · v" + m.version,
      m.dataset,
      "Class order: " + m.classes.join(", "),
      "Training, validation, test trials: " + m.split_sizes.join(", "),
      "Held-out subjects: " + m.config.test.join(", "),
      "Held-out trial hash: " + m.heldout_sha256,
      "",
      "Training accuracy: " + pct(m.training?.accuracy),
      "Validation accuracy: " + pct(m.validation.accuracy),
      "TEST METRICS",
      ...[
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "precision",
        "recall",
      ].map((k) => k + " = " + pct(t[k])),
      "",
      "CONFUSION MATRIX (annotation rows, prediction columns)",
      ...t.matrix.map((r) => r.join("  ")),
      "",
      "Training duration (s): " + m.train_seconds,
      "Batch ms per trial: " + m.ms_per_trial,
      "",
      "Original subject-independent measurements. Independent session labels are unavailable.",
    ];
    download(m.id + "-evaluation.txt", lines.join("\n"));
  }
  function exportReport(kind: string) {
    if (real) {
      location.href = "/api/reports/" + model.id + "/" + kind;
    } else
      download(
        model.id + "-" + kind,
        kind === "report.json"
          ? JSON.stringify(model, null, 2)
          : demo.csv[model.id],
      );
  }
  const finished = jobs.filter((j) => j.status === "succeeded");
  const jobtable = (
    <Table
      heads={["Job", "Model", "Status", "Created", "Progress", "Action"]}
      rows={jobs.map((j) => [
        j.id.slice(0, 8),
        j.model,
        j.status,
        date(j.created),
        j.progress + "%",
        <button
          onClick={() => {
            JI(j.id);
            go("Results");
          }}
        >
          Inspect
        </button>,
      ])}
    />
  );
  return (
    <div className="shell">
      <aside className={menu ? "open" : ""}>
        <div className="brand">
          <Activity /> Neurofield
        </div>
        <div className="brandnote">ELECTROPHYSIOLOGY LAB</div>
        <nav>
          {nav.map(([p, Icon], i) => (
            <React.Fragment key={p}>
              {[0, 4, 9].includes(i) && (
                <h5>
                  {i === 0 ? "Workspace" : i === 4 ? "Research" : "Operations"}
                </h5>
              )}
              <button
                className={p === page ? "active" : ""}
                onClick={() => go(p)}
              >
                <Icon size={17} />
                {p}
              </button>
            </React.Fragment>
          ))}
        </nav>
        <footer>
          <i />
          {real ? "Local inference" : "Browser demo"}
        </footer>
      </aside>
      <main>
        <div className="top">
          <button
            className="mobile"
            onClick={() => setMenu(!menu)}
            aria-label="Navigation"
          >
            <Menu />
          </button>
          <span>
            Research workspace <ChevronRight size={14} /> <b>{page}</b>
          </span>
          <div className="mode">
            <button
              disabled={busy}
              className={!real ? "on" : ""}
              onClick={() => toggle(false)}
            >
              Demo
            </button>
            <button
              disabled={busy}
              className={real ? "on" : ""}
              onClick={() => toggle(true)}
            >
              Real inference
            </button>
          </div>
        </div>
        <div className="content">
          <div className="eyebrow">
            <i /> MOTOR IMAGERY LAB
          </div>
          <h1>{page === "Overview" ? "Workspace overview" : page}</h1>
          <p className="subtitle">
            {descriptions[nav.findIndex((n) => n[0] === page)]}
          </p>
          {!real && (
            <div className="notice">
              <FlaskConical size={16} /> Browser demo · Recorded PhysioNet
              signals and saved predictions. Live model execution is available
              in Real inference.
            </div>
          )}
          {err && (
            <div role="alert" className="error">
              {err}
            </div>
          )}
          {msg && (
            <div role="status" className="notice">
              {msg}
            </div>
          )}
          {page === "Overview" && (
            <>
              <div className="stats">
                <Stat name="Recordings" value={recs.length} />
                <Stat
                  name="Processed trial predictions"
                  value={finished.reduce((n, j) => n + j.result.length, 0)}
                />
                <Stat name="Completed jobs" value={finished.length} />
                <Stat
                  name="Model families"
                  value={new Set(models.map((m) => m.name)).size}
                />
              </div>
              <div className="grid">
                <Panel
                  title="Signal monitor"
                  extra={
                    <button onClick={() => go("Signal explorer")}>
                      Explore ↗
                    </button>
                  }
                >
                  <small>
                    {rec?.name || "No recording"} · sensorimotor channels
                  </small>
                  {showTrace}
                </Panel>
                <Panel title="Start an analysis">
                  <div className="flow">
                    {[
                      ["Load recording", "Upload"],
                      ["Inspect signals", "Signal explorer"],
                      ["Classify trials", "Results"],
                    ].map(([s, p], i) => (
                      <button onClick={() => go(p)} key={s}>
                        <span>0{i + 1}</span>
                        {s}
                        <ChevronRight size={16} />
                      </button>
                    ))}
                  </div>
                  <p className="status">
                    <i />
                    {health.backend || "Connecting"} ·{" "}
                    {health.worker || "worker unknown"}
                  </p>
                </Panel>
              </div>
              <Panel
                title="Four-class performance"
                extra={
                  <button onClick={() => go("Accuracy")}>Compare ↗</button>
                }
              >
                <Table
                  heads={[
                    "Four-class model",
                    "Test accuracy",
                    "Balanced accuracy",
                    "Macro F1",
                  ]}
                  rows={models
                    .filter((m) => m.classes.length === 4)
                    .map((m) => [
                      m.name + " · v" + m.version,
                      pct(m.test.accuracy),
                      pct(m.test.balanced_accuracy),
                      pct(m.test.macro_f1),
                    ])}
                />
              </Panel>
              <Panel
                title="Recent jobs"
                extra={
                  <small>
                    {jobs.filter((j) => j.status === "queued").length} queued ·{" "}
                    {jobs.filter((j) => j.status === "running").length} running
                    · {jobs.filter((j) => j.status === "failed").length} failed
                  </small>
                }
              >
                {jobtable}
              </Panel>
            </>
          )}
          {page === "Upload" && (
            <Panel title="Recording intake">
              <div className="intake">
                <FolderUp size={40} />
                <h2>Import an EEG recording</h2>
                <p>
                  PhysioNet EDF+ · 32 MB maximum · preserve the SxxxRyy.edf
                  filename for class mapping.
                </p>
                {real ? (
                  <label className="primary">
                    Choose EDF file
                    <input
                      type="file"
                      accept=".edf"
                      disabled={busy}
                      hidden
                      onChange={(e) =>
                        e.target.files?.[0] && upload(e.target.files[0])
                      }
                    />
                  </label>
                ) : (
                  <button onClick={() => toggle(true)}>
                    Switch to real upload
                  </button>
                )}
                {real && busy && <progress value={progress} max={100} />}
              </div>
              <h3>Example recording</h3>
              <p>Subject 011 · run 04 · left and right fist imagery</p>
              <button
                className="primary"
                disabled={busy || !demo}
                onClick={loadSample}
              >
                Load sample recording
              </button>
            </Panel>
          )}
          {["Signal explorer", "Preprocessing"].includes(page) && (
            <>
              <Panel title="Signal controls">
                <div className="controls">
                  {chooseRec}
                  <Select
                    title="Trace"
                    value={layer}
                    set={L}
                    items={["Both", "Raw", "Filtered"].map((x) => [x, x])}
                  />
                  <Num
                    title="Window (s)"
                    value={width}
                    set={(n: number) => W(Math.min(10, Math.max(0.25, n)))}
                    min=".25"
                    max="10"
                    step=".25"
                  />
                  <Select
                    title="Jump to cue"
                    value=""
                    set={(x: string) => T(Number(x))}
                    items={[
                      ["", "Select trial"],
                      ...(rec?.trials || []).map((t: any, i: number) => [
                        t.start,
                        "Trial " + (i + 1) + " · " + t.start + " s",
                      ]),
                    ]}
                  />
                </div>
                <div className="chips">
                  {(real ? rec?.channels : demo?.channels)?.map((c: string) => (
                    <button
                      className={channels.includes(c) ? "chosen" : ""}
                      key={c}
                      onClick={() =>
                        C(
                          channels.includes(c)
                            ? channels.length > 1
                              ? channels.filter((x) => x !== c)
                              : channels
                            : [...channels, c],
                        )
                      }
                    >
                      {c}
                    </button>
                  ))}
                </div>
                <label>
                  Start time · {start.toFixed(1)} s
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, (rec?.duration || 0) - width)}
                    step=".1"
                    value={start}
                    onChange={(e) => T(+e.target.value)}
                  />
                </label>
              </Panel>
              <Panel
                title="Waveform inspection"
                extra={<small>Ochre · raw　 Teal · filtered</small>}
              >
                {showTrace}
              </Panel>
              {page === "Preprocessing" && (
                <Panel title="Epoch configuration">
                  <p>
                    {real
                      ? "Preview settings apply to exploration. Inference uses the exact filter and channel order saved in the selected bundle."
                      : "Recorded preview uses the original 8–30 Hz passband, 0.5 s offset and 3 s epochs."}
                  </p>
                  {real && (
                    <div className="controls">
                      {[
                        ["low", "Low cutoff (Hz)"],
                        ["high", "High cutoff (Hz)"],
                        ["reject_uv", "Reject peak-to-peak (µV, 0 = off)"],
                        ["offset", "Cue offset (s)"],
                        ["seconds", "Epoch length (s)"],
                      ].map(([k, n]) => (
                        <Num
                          key={k}
                          title={n}
                          value={cfg[k]}
                          step=".1"
                          set={(v: number) => {
                            const c = { ...cfg, [k]: v };
                            G(c);
                            store("nf.cfg", c);
                            P(null);
                          }}
                        />
                      ))}
                    </div>
                  )}
                  <button
                    disabled={!rec || busy}
                    className="primary"
                    onClick={() =>
                      action(async () => {
                        P(
                          real
                            ? await api(
                                "recordings/" + rec.id + "/preprocess",
                                { ...cfg, channels },
                              )
                            : {
                                accepted: demo.results["CNN-4-v1.0"].length,
                                rejected:
                                  rec.trials.length -
                                  demo.results["CNN-4-v1.0"].length,
                                config: defaults,
                              },
                        );
                      })
                    }
                  >
                    {real ? "Extract trials" : "View recorded extraction"}
                  </button>
                  {real && rec && (
                    <button
                      onClick={() =>
                        action(async () => {
                          const rows = await api(
                            "recordings/" + rec.id + "/preprocess",
                          );
                          S(
                            rows.length
                              ? rows
                                  .map(
                                    (r) =>
                                      date(r.created) +
                                      " · " +
                                      r.revision +
                                      " · " +
                                      r.accepted +
                                      " accepted",
                                  )
                                  .join(" | ")
                              : "No saved extractions.",
                          );
                        })
                      }
                    >
                      Extraction history
                    </button>
                  )}
                  {prep && (
                    <p>
                      {prep.accepted} epochs accepted · {prep.rejected} rejected
                      · configuration {prep.revision || "v1"}
                    </p>
                  )}
                </Panel>
              )}
            </>
          )}
          {page === "Models" && (
            <>
              <Panel title="Model registry">
                <div className="controls">{chooseModel}</div>
                {model && (
                  <>
                    <h3>
                      {model.name} · v{model.version}
                    </h3>
                    <p>{model.architecture}</p>
                    <div className="stats">
                      <Stat
                        name="Training trials"
                        value={model.split_sizes[0]}
                      />
                      <Stat
                        name="Validation accuracy"
                        value={pct(model.validation.accuracy)}
                      />
                      <Stat
                        name="Test accuracy"
                        value={pct(model.test.accuracy)}
                      />
                      <Stat
                        name="Batch latency / trial"
                        value={model.ms_per_trial.toFixed(2) + " ms"}
                      />
                    </div>
                    <p>
                      {model.dataset} · trained checkpoint ·{" "}
                      {model.classes.join(" / ")}
                    </p>
                    <details>
                      <summary>Training configuration and checksum</summary>
                      <pre>
                        {JSON.stringify(
                          {
                            config: model.config,
                            preprocess: model.preprocess,
                            sha256: model.sha256,
                          },
                          null,
                          2,
                        )}
                      </pre>
                    </details>
                  </>
                )}
              </Panel>
            </>
          )}
          {page === "Results" && (
            <>
              <Panel
                title={
                  real
                    ? "Classify a recording"
                    : "Replay a recorded classification"
                }
              >
                <div className="controls">
                  {chooseRec}
                  {chooseModel}
                  <button
                    className="primary"
                    disabled={busy || !rec || !model}
                    onClick={classify}
                  >
                    <Play size={15} />
                    {real ? "Queue inference" : "Replay predictions"}
                  </button>
                </div>
              </Panel>
              {job && (
                <Panel title="Trial predictions">
                  <Select
                    title="Job history"
                    value={job.id}
                    set={JI}
                    items={jobs.map((j) => [
                      j.id,
                      j.model + " · " + j.id.slice(0, 8),
                    ])}
                  />
                  <p>
                    {job.model} · {job.status} · {job.result.length} classified
                    trials{" "}
                    {job.started && job.completed
                      ? " · " +
                        (job.completed - job.started).toFixed(2) +
                        " s elapsed"
                      : ""}
                  </p>
                  {job.error && <p className="error">{job.error}</p>}
                  <small>
                    Scores follow bundle class order. Neural models return
                    logits. Ridge returns decision margins. The highest score
                    selects the class. Scores are uncalibrated.
                  </small>
                  <Table
                    heads={[
                      "Trial",
                      "Start (s)",
                      "Annotation",
                      "Prediction",
                      "Class scores",
                    ]}
                    rows={job.result.map((r: any, i: number) => [
                      i + 1,
                      r.start.toFixed(2),
                      r.annotation,
                      r.prediction,
                      r.scores.map((s: number) => s.toFixed(2)).join(" / "),
                    ])}
                  />
                </Panel>
              )}
            </>
          )}
          {page === "Accuracy" && (
            <Accuracy
              m={model}
              cohort={cohort}
              choose={chooseModel}
              set={MI}
              Table={Table}
              Matrix={Matrix}
            />
          )}
          {["Comparison", "Evaluation"].includes(page) && (
            <>
              <Panel title="Evaluation cohort">
                <div className="controls">
                  {chooseModel}
                  {page === "Comparison" && (
                    <Select
                      title="Chart metric"
                      value={metric}
                      set={Metric}
                      items={[
                        ["accuracy", "Accuracy"],
                        ["balanced_accuracy", "Balanced accuracy"],
                        ["macro_f1", "Macro F1"],
                        ["precision", "Macro precision"],
                        ["recall", "Macro recall"],
                      ]}
                    />
                  )}
                </div>
                {model && (
                  <p>
                    {model.split_sizes[2]} held-out trials · subjects{" "}
                    {model.config.test.join(", ")} · {model.classes.length}{" "}
                    classes · measured by this implementation
                  </p>
                )}
              </Panel>
              {model && (
                <>
                  {page === "Comparison" ? (
                    <Panel title="Held-out performance">
                      <div className="bars">
                        {cohort.map((m) => (
                          <button key={m.id} onClick={() => MI(m.id)}>
                            <b>{m.name}</b>
                            <span>
                              <i
                                style={{ width: m.test[metric] * 100 + "%" }}
                              />
                            </span>
                            <strong>{pct(m.test[metric])}</strong>
                          </button>
                        ))}
                      </div>
                      <Table
                        heads={[
                          "Model",
                          "Accuracy",
                          "Balanced",
                          "Macro F1",
                          "Precision",
                          "Recall",
                          "Train (s)",
                          "ms / trial",
                          "Worker peak (MiB)",
                        ]}
                        rows={cohort.map((m) => [
                          m.name,
                          ...[
                            "accuracy",
                            "balanced_accuracy",
                            "macro_f1",
                            "precision",
                            "recall",
                          ].map((k) => pct(m.test[k])),
                          m.train_seconds.toFixed(1),
                          m.ms_per_trial.toFixed(2),
                          m.benchmark?.sampled_process_peak_mib ?? "—",
                        ])}
                      />
                    </Panel>
                  ) : (
                    <>
                      <Panel title="Held-out groups">
                        <Table
                          heads={["Group", "ID", "Trials", "Accuracy"]}
                          rows={Object.entries(model.groups).flatMap(
                            ([name, entries]: any) =>
                              Object.entries(entries).map(([id, v]: any) => [
                                name,
                                id,
                                v.n,
                                pct(v.accuracy),
                              ]),
                          )}
                        />
                        <small>
                          The dataset identifies runs. Separate session IDs are
                          unavailable.
                        </small>
                      </Panel>
                      <Panel
                        title={
                          model.name === "MiniRocket"
                            ? "Validation by ridge penalty"
                            : "Learning curves"
                        }
                      >
                        {model.name === "MiniRocket" ? (
                          <Table
                            heads={["Alpha", "Validation balanced accuracy"]}
                            rows={model.curve.map((v: any) => [
                              v.alpha,
                              pct(v.validation),
                            ])}
                          />
                        ) : (
                          <>
                            <svg
                              className="curve"
                              role="img"
                              aria-label="Training and validation loss by epoch"
                              viewBox="0 0 600 130"
                              preserveAspectRatio="none"
                            >
                              {["train", "validation"].map((k, j) => {
                                const max = Math.max(
                                  ...model.curve.flatMap((p: any) => [
                                    p.train,
                                    p.validation,
                                  ]),
                                );
                                return (
                                  <polyline
                                    key={k}
                                    fill="none"
                                    stroke={j ? "#a06c42" : "#267d70"}
                                    strokeWidth="2.5"
                                    points={model.curve
                                      .map((v: any, i: number) =>
                                        [
                                          5 +
                                            (i * 590) /
                                              Math.max(
                                                1,
                                                model.curve.length - 1,
                                              ),
                                          125 - (v[k] * 115) / max,
                                        ].join(","),
                                      )
                                      .join(" ")}
                                  />
                                );
                              })}
                            </svg>
                            <small>
                              Epoch 1 → {model.curve.length} · teal = train loss
                              · ochre = validation loss
                            </small>
                            <details>
                              <summary>Exact loss values</summary>
                              <Table
                                heads={[
                                  "Epoch",
                                  "Train loss",
                                  "Validation loss",
                                ]}
                                rows={model.curve.map((v: any) => [
                                  v.epoch,
                                  v.train.toFixed(3),
                                  v.validation.toFixed(3),
                                ])}
                              />
                            </details>
                          </>
                        )}
                      </Panel>
                    </>
                  )}
                  <Panel title={model.name + " · confusion matrix"}>
                    <Matrix m={model} />
                  </Panel>
                  <Panel title="Class performance">
                    <Table
                      heads={["Class", "Precision", "Recall", "F1", "Trials"]}
                      rows={model.classes.map((c: string, i: number) => {
                        const v = model.test.report[i];
                        return [
                          c,
                          pct(v.precision),
                          pct(v.recall),
                          pct(v["f1-score"]),
                          v.support,
                        ];
                      })}
                    />
                    <div className="actions">
                      <button onClick={textReport}>
                        <Download size={15} /> Research report
                      </button>
                      <button onClick={() => exportReport("report.json")}>
                        <Download size={15} /> Evaluation JSON
                      </button>
                      <button onClick={() => exportReport("predictions.csv")}>
                        <Download size={15} /> Trial CSV
                      </button>
                    </div>
                  </Panel>
                </>
              )}
            </>
          )}
          {page === "Results" &&
            job?.status === "succeeded" &&
            related.size > 1 && (
              <Panel title="Predictions across models">
                <small>
                  Latest completed job per bundle for this recording. Rows align
                  by epoch start time.
                </small>
                <Table
                  heads={["Start (s)", ...related.keys()]}
                  rows={job.result.map((r) => [
                    r.start.toFixed(2),
                    ...Array.from(
                      related.values(),
                      (j) =>
                        j.result.find((q) => q.start === r.start)?.prediction ||
                        "—",
                    ),
                  ])}
                />
              </Panel>
            )}
          {page === "Jobs" && (
            <Panel title="Processing history">
              {jobtable}
              {jobs
                .filter((j) => j.status === "failed")
                .map((j) => (
                  <p key={j.id}>
                    {j.id.slice(0, 8)} · {j.error}{" "}
                    <button
                      disabled={busy}
                      onClick={() =>
                        action(async () => {
                          await api("jobs/" + j.id + "/retry", {});
                          await refresh();
                        })
                      }
                    >
                      Retry
                    </button>
                  </p>
                ))}
            </Panel>
          )}
          {page === "Dataset" && (
            <>
              <Panel title="PhysioNet EEGMMIDB">
                <p>
                  Imagined movements from EDF+ annotations. Each recording
                  retains its subject, run and cue timing.
                </p>
                {chooseRec}
                {rec && (
                  <>
                    <div className="stats">
                      <Stat name="Subject" value={rec.subject ?? "Unknown"} />
                      <Stat name="Run" value={rec.run ?? "Unknown"} />
                      <Stat name="Channels" value={rec.channels.length} />
                      <Stat name="Sample rate" value={rec.rate + " Hz"} />
                    </div>
                    <p>
                      {rec.name} · {rec.duration.toFixed(1)} s ·{" "}
                      {rec.trials.length} imagery cues · session ID unavailable
                    </p>
                    <Table
                      heads={["Class", "Cues"]}
                      rows={labels.map((l, i) => [
                        l,
                        rec.trials.filter((t: any) => t.label === i).length,
                      ])}
                    />
                    <details>
                      <summary>Trial annotations</summary>
                      <Table
                        heads={["Start (s)", "Duration (s)", "Label"]}
                        rows={rec.trials.map((t: any) => [
                          t.start,
                          t.duration,
                          labels[t.label],
                        ])}
                      />
                    </details>
                  </>
                )}
              </Panel>
              <Panel title="Corpus inventory">
                <Table
                  heads={[
                    "Recording",
                    "Subject",
                    "Run",
                    "Channels",
                    "Duration",
                    "Trials",
                  ]}
                  rows={recs.map((r) => [
                    r.name,
                    r.subject ?? "—",
                    r.run ?? "—",
                    r.channels.length,
                    r.duration + " s",
                    r.trials.length,
                  ])}
                />
              </Panel>
            </>
          )}
          {page === "Methodology" && (
            <Panel title="Study protocol">
              <h3>Label assignment</h3>
              <p>
                Runs 04, 08 and 12 map T1/T2 to left/right fist imagery. Runs
                06, 10 and 14 map T1/T2 to both fists/both feet imagery. Rest
                cues and executed movement runs are excluded.
              </p>
              <h3>Signal processing</h3>
              <p>
                Version 2 uses 21 motor-region electrodes and a 4–38 Hz
                passband. Five bands capture spatial power and correlations
                across short windows. Version 1 uses nine channels and 8–30 Hz.
                Both use 160 Hz sampling, 3 s epochs starting 0.5 s after the
                cue and a 350 µV peak-to-peak rejection threshold.
              </p>
              <h3>Validation protocol</h3>
              <p>
                Version 2 fits on 30 participants (1–8, 13–34), validates on
                eight (9–10, 35–40), then tests on eight fresh participants
                (41–48). All candidate and epoch choices use validation balanced
                accuracy. Both imagery-only features and features relative to
                the preceding 1.5 s baseline are compared. Every checkpoint is
                locked before final evaluation. Only training trials receive
                augmentation. The earlier v1 pilot is retained separately.
              </p>
              <h3>Interpretation</h3>
              <p>
                These are original cohort measurements. Limited test subjects
                limit generalization. Four-class labels also depend on the run
                paradigm. Repeated inspection of this test set compromises its
                independence for future tuning. No paper metrics were
                reproduced.
              </p>
              <a
                href="https://physionet.org/content/eegmmidb/1.0.0/"
                target="_blank"
                rel="noreferrer"
              >
                Dataset, attribution and license ↗
              </a>
            </Panel>
          )}
          {page === "Settings" && (
            <>
              <Panel title="System health">
                <Table
                  heads={["Service or resource", "Status"]}
                  rows={[
                    ["Execution mode", real ? "Local API" : "Browser playback"],
                    ["Backend", health.backend || "Unknown"],
                    ["Worker", health.worker || "Unknown"],
                    ["Worker concurrency", health.concurrency ?? "—"],
                    ["System CPU", health.cpu != null ? health.cpu + "%" : "—"],
                    [
                      "System memory",
                      health.memory != null ? health.memory + "%" : "—",
                    ],
                    ["Python", health.python || "—"],
                  ]}
                />
              </Panel>
              <Panel title="Workspace settings">
                <div className="controls">
                  {chooseModel}
                  <Select
                    title="Signal display"
                    value={layer}
                    set={L}
                    items={["Both", "Raw", "Filtered"].map((x) => [x, x])}
                  />
                </div>
                <p>
                  Active profile · PhysioNet EEGMMIDB. Model bundles carry a
                  fixed preprocessing recipe.
                </p>
                <button onClick={() => go("Preprocessing")}>
                  Open preprocessing
                </button>
              </Panel>
            </>
          )}
        </div>
      </main>
    </div>
  );
}
const root = document.getElementById("root");
if (root) createRoot(root).render(<App />);
export default App;
