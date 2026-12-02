import React from "react";
import { pct } from "./core";

export function targetStatus(split: string, value: number) {
  if (value == null) return "Unavailable";
  if (split === "Training")
    return value < 0.82
      ? "Below range"
      : value > 0.9
        ? "Above range"
        : "In range";
  return value > (split === "Validation" ? 0.6 : 0.75)
    ? "Reached"
    : "Below target";
}
function Curve({ rows, loss = false }: { rows: any[]; loss?: boolean }) {
  const keys = loss
    ? ["train", "validation"]
    : ["train_accuracy", "validation_accuracy"];
  const max = loss
    ? Math.max(...rows.flatMap((r) => keys.map((k) => r[k])), 0.01)
    : 1;
  const x = (i: number) => 56 + (510 * i) / Math.max(rows.length - 1, 1);
  const y = (v: number) => 132 - (116 * v) / max;
  return (
    <figure style={{ margin: "12px 0" }}>
      <figcaption>
        <b>{loss ? "Cross-entropy loss" : "Accuracy by epoch"}</b> · teal =
        training · orange = validation
      </figcaption>
      <svg
        role="img"
        aria-label={loss ? "Loss curves" : "Accuracy curves"}
        viewBox="0 0 590 155"
        style={{ width: "100%", maxHeight: 170 }}
      >
        {[0, 0.5, 1].map((a) => (
          <g key={a}>
            <path d={`M55 ${y(max * a)} H575`} stroke="#dae3da" />
            <text x="5" y={y(max * a) + 4} fontSize="11">
              {loss ? (max * a).toFixed(2) : pct(a)}
            </text>
          </g>
        ))}
        {keys.map((k, j) => (
          <polyline
            key={k}
            fill="none"
            stroke={j ? "#a56b37" : "#21796b"}
            strokeWidth="2"
            points={rows.map((r, i) => x(i) + "," + y(r[k])).join(" ")}
          />
        ))}
        <text x="54" y="152" fontSize="11">
          Epoch 1
        </text>
        <text x="535" y="152" fontSize="11">
          {rows.length}
        </text>
      </svg>
    </figure>
  );
}
export default function Accuracy({
  m,
  cohort,
  choose,
  set,
  Table,
  Matrix,
}: any) {
  if (!m)
    return <section className="panel">Waiting for model metrics…</section>;
  const splits = ["Training", "Validation", "Test"],
    key = ["training", "validation", "test"];
  const neural = m.name !== "MiniRocket",
    gap = (m.training?.accuracy - m.validation.accuracy) * 100;
  return (
    <>
      <section className="panel">
        <header>
          <h2>Accuracy dashboard</h2>
        </header>
        {choose}
        <p>
          {m.dataset} · {m.classes.length} classes · {m.split_sizes.join(" / ")}{" "}
          train / validation / test trials
        </p>
        <Table
          heads={[
            "Split",
            "Measured accuracy",
            "Target",
            "Outcome",
            "Balanced accuracy",
            "Macro F1",
          ]}
          rows={splits.map((s, i) => [
            s,
            pct(m[key[i]]?.accuracy),
            ["82–90%", ">60%", ">75%"][i],
            targetStatus(s, m[key[i]]?.accuracy),
            pct(m[key[i]]?.balanced_accuracy),
            pct(m[key[i]]?.macro_f1),
          ])}
        />
        {m.training && (
          <p>
            Training minus validation accuracy is{" "}
            <b>{gap.toFixed(1)} percentage points</b>.{" "}
            {gap >= 10
              ? "This gap suggests overfitting, subject variability, or both."
              : gap <= 5 && m.validation.accuracy < 0.6
                ? "Both splits have limited accuracy. The features or model capacity may be limiting performance."
                : "Use the learning history and subject-level results to interpret this gap."}
          </p>
        )}
      </section>
      <section className="panel">
        <header>
          <h2>Model comparison</h2>
        </header>
        <small>
          Identical held-out trials · click a model to inspect its checkpoint
        </small>
        <Table
          heads={[
            "Model",
            "Training",
            "Validation",
            "Test accuracy",
            "Test balanced accuracy",
            "Test macro F1",
          ]}
          rows={cohort.map((v) => [
            <button onClick={() => set(v.id)}>{v.name}</button>,
            pct(v.training?.accuracy),
            pct(v.validation.accuracy),
            pct(v.test.accuracy),
            pct(v.test.balanced_accuracy),
            pct(v.test.macro_f1),
          ])}
        />
        <div className="bars">
          {cohort.map((v) => (
            <button
              key={v.id}
              onClick={() => set(v.id)}
              aria-label={"Inspect " + v.name + " test accuracy"}
            >
              <b>{v.name}</b>
              <span>
                <i style={{ width: v.test.accuracy * 100 + "%" }} />
              </span>
              <strong>{pct(v.test.accuracy)}</strong>
            </button>
          ))}
        </div>
      </section>
      <section className="panel">
        <header>
          <h2>Per-class accuracy</h2>
        </header>
        <small>
          Correct predictions divided by the number of annotated trials in each
          class (recall).
        </small>
        <Table
          heads={["Class", "Training", "Validation", "Test", "Test trials"]}
          rows={m.classes.map((c, i) => [
            c,
            ...key.map((k) => pct(m[k]?.report[i].recall)),
            m.test.report[i].support,
          ])}
        />
        <h3>Test confusion matrix</h3>
        <Matrix m={m} />
      </section>
      <section className="panel">
        <header>
          <h2>{m.name} training history</h2>
        </header>
        {neural ? (
          <>
            {m.curve[0]?.train_accuracy != null && <Curve rows={m.curve} />}
            <Curve rows={m.curve} loss />
            <details>
              <summary>Epoch measurements</summary>
              <Table
                heads={[
                  "Epoch",
                  "Train accuracy",
                  "Validation accuracy",
                  "Train loss",
                  "Validation loss",
                  "Learning rate",
                ]}
                rows={m.curve.map((r) => [
                  r.epoch,
                  pct(r.train_accuracy),
                  pct(r.validation_accuracy),
                  r.train.toFixed(4),
                  r.validation.toFixed(4),
                  r.lr ?? "—",
                ])}
              />
            </details>
          </>
        ) : (
          <p>
            Ridge fits each penalty directly. Validation results are recorded
            per configuration. Epoch-wise loss is inapplicable.
          </p>
        )}
        {m.selected && (
          <>
            <h3>Selected configuration</h3>
            <p>
              {Object.entries(m.selected)
                .map(([k, v]) => k + " = " + v)
                .join(" · ")}
            </p>
            <details open={!neural}>
              <summary>Compare validation runs</summary>
              {neural ? (
                <Table
                  heads={[
                    "Profile",
                    "Width",
                    "Dropout",
                    "Learning rate",
                    "Chosen epoch",
                    "Train accuracy",
                    "Validation accuracy",
                    "Validation balanced",
                  ]}
                  rows={m.candidates.map(({ settings: h, curve, profile }) => {
                    const r = curve[h.epoch - 1];
                    return [
                      profile,
                      h.width,
                      h.dropout,
                      h.lr,
                      h.epoch,
                      pct(r.train_accuracy),
                      pct(r.validation_accuracy),
                      pct(r.validation_balanced_accuracy),
                    ];
                  })}
                />
              ) : (
                <Table
                  heads={[
                    "Profile",
                    "Kernels",
                    "Ridge alpha",
                    "Train accuracy",
                    "Validation accuracy",
                    "Validation balanced",
                  ]}
                  rows={m.candidates.map((r) => [
                    r.profile,
                    r.kernels,
                    r.alpha,
                    pct(r.train_accuracy),
                    pct(r.validation_accuracy),
                    pct(r.validation),
                  ])}
                />
              )}
            </details>
          </>
        )}
        {!m.training && (
          <p>
            Version 1 retained validation and test metrics. Training accuracy
            was not recorded for this pilot.
          </p>
        )}
      </section>
    </>
  );
}
