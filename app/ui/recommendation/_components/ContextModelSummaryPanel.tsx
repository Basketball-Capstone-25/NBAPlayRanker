// How the Context ML shot model was chosen and what drives it (SCRUM-991).

"use client";

import React, { useEffect, useState } from "react";
import { fetchContextModelSummary, type ContextModelSummary } from "../../../services/recommendation";

function pct(x: number, digits = 1) {
  return `${(x * 100).toFixed(digits)}%`;
}

/** Inputs the coach changes on this page, and which model input each one feeds. */
const COACH_INPUTS: { control: string; feeds: string }[] = [
  { control: "Score margin", feeds: "Score margin (Stage 2)" },
  { control: "Period", feeds: "Period and seconds left in the game (Stage 2)" },
  { control: "Time remaining", feeds: "Seconds left in the period and in the game (Stage 2)" },
  { control: "Seasons and teams", feeds: "Stage 1 play-type PPP and each play's shot mix" },
];

export default function ContextModelSummaryPanel() {
  const [data, setData] = useState<ContextModelSummary | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchContextModelSummary(ctrl.signal)
      .then(setData)
      .catch((e) => {
        if (e?.name !== "AbortError") setError(true);
      });
    return () => ctrl.abort();
  }, []);

  if (error) return null;
  if (!data) return <p className="muted">Loading model summary…</p>;
  return <ModelSummaryView data={data} />;
}

/** The model summary itself, kept separate from the fetch so it can be tested. */
export function ModelSummaryView({ data }: { data: ContextModelSummary }) {
  const contextShare = data.feature_importance
    .filter((f) => f.group === "game context")
    .reduce((sum, f) => sum + f.share, 0);
  const maxShare = Math.max(...data.feature_importance.map((f) => f.share), 0.0001);
  const gainRows: [string, string][] = [
    ["all", "All shots"],
    ["clutch (Q4/OT, last 5 min, within 5)", "Clutch"],
    ["last 2 min, trailing", "Last 2 min, trailing"],
  ];

  return (
    <div style={{ display: "grid", gap: 10 }} data-testid="context-model-summary">
      <div className="card" style={{ padding: 12 }}>
        <div className="sectionTitle" style={{ marginBottom: 6 }}>
          <h2>Stacked model</h2>
          <span className="badge">2 stages</span>
        </div>
        <ol className="muted" style={{ paddingLeft: 18, margin: 0, lineHeight: 1.65 }}>
          <li>
            <strong>Stage 1:</strong> the ML play-type model predicts each play&apos;s PPP for the matchup.
          </li>
          <li>
            <strong>Stage 2:</strong> {data.chosen_model.toLowerCase()} predicts the make chance of each shot the play
            usually produces, in this score and clock.
          </li>
          <li>
            Situation multiplier = expected points in this situation ÷ the play&apos;s usual expected points. Final PPP =
            Stage 1 × multiplier.
          </li>
        </ol>
      </div>

      <div className="card" style={{ padding: 12 }}>
        <div className="sectionTitle" style={{ marginBottom: 6 }}>
          <h2>Model selection</h2>
          <span className="badge">Holdout</span>
        </div>
        <p className="muted" style={{ marginTop: 0 }}>
          Trained on {data.train_seasons[0]} to {data.train_seasons[data.train_seasons.length - 1]}, chosen on{" "}
          {data.validation_season} ({data.selection_rule}), tested on {data.test_season}.
        </p>
        <div className="tableWrap">
          <table data-testid="model-candidates">
            <thead>
              <tr>
                <th>Model</th>
                <th>Why tested</th>
                <th>Validation log loss</th>
                <th>Test log loss</th>
                <th>Test AUC</th>
              </tr>
            </thead>
            <tbody>
              {data.candidates.map((c) => (
                <tr key={c.model} className={c.model === data.chosen_model ? "topPickRow" : undefined}>
                  <td style={{ fontWeight: 800 }}>{c.model}</td>
                  <td>{c.why}</td>
                  <td>{c.validation_log_loss.toFixed(4)}</td>
                  <td>{c.test_log_loss.toFixed(4)}</td>
                  <td>{c.test_auc.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ padding: 12 }}>
        <div className="sectionTitle" style={{ marginBottom: 6 }}>
          <h2>What drives a make</h2>
          <span className="badge">{data.test_season}</span>
        </div>
        <p className="muted" style={{ marginTop: 0 }}>
          Permutation importance: how much worse the model gets when one input is shuffled. Game context is{" "}
          {pct(contextShare)} of the total.
        </p>
        <div style={{ display: "grid", gap: 4 }} data-testid="feature-importance">
          {data.feature_importance.map((f) => (
            <div key={f.feature} style={{ display: "grid", gridTemplateColumns: "180px 1fr 56px", gap: 8, alignItems: "center" }}>
              <span>
                {f.label} <span className="muted" style={{ fontSize: 11 }}>({f.group})</span>
              </span>
              <span style={{ background: "rgba(127,127,127,.15)", borderRadius: 4, height: 10 }}>
                <span
                  style={{
                    display: "block",
                    height: 10,
                    borderRadius: 4,
                    width: `${(f.share / maxShare) * 100}%`,
                    background: f.group === "shot" ? "var(--accent, #3b82f6)" : "#f59e0b",
                  }}
                />
              </span>
              <span className="mono">{pct(f.share)}</span>
            </div>
          ))}
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 10, marginTop: 12 }}>
          <div className="tableWrap">
            <table data-testid="feature-correlation">
              <thead>
                <tr>
                  <th>Input</th>
                  <th>Correlation with made</th>
                </tr>
              </thead>
              <tbody>
                {data.correlation.map((c) => (
                  <tr key={c.feature}>
                    <td>{c.label}</td>
                    <td className="mono">{c.correlation >= 0 ? "+" : ""}{c.correlation.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="tableWrap">
            <table>
              <thead>
                <tr>
                  <th>Situation</th>
                  <th>Make rate</th>
                  <th>Shots</th>
                </tr>
              </thead>
              <tbody>
                {data.make_rate_by_situation.map((s) => (
                  <tr key={s.value}>
                    <td>{s.value}</td>
                    <td className="mono">{pct(s.make_rate)}</td>
                    <td className="mono">{s.shots.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <p className="muted" style={{ marginBottom: 0 }}>
          Log-loss gain from game context ({data.test_season}, 95% CI by game):{" "}
          {gainRows
            .filter(([key]) => data.context_gain[key])
            .map(([key, label]) => {
              const g = data.context_gain[key]!;
              return `${label} ${g.mean.toFixed(4)} [${g.ci95[0].toFixed(4)}, ${g.ci95[1].toFixed(4)}]`;
            })
            .join(" · ")}
        </p>
      </div>

      <div className="card" style={{ padding: 12 }}>
        <div className="sectionTitle" style={{ marginBottom: 6 }}>
          <h2>What you can change</h2>
          <span className="badge">Inputs</span>
        </div>
        <ul className="muted" style={{ paddingLeft: 18, margin: 0, lineHeight: 1.65 }}>
          {COACH_INPUTS.map((i) => (
            <li key={i.control}>
              <strong>{i.control}</strong> → {i.feeds}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
