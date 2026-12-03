// Holdout evidence for the Context ML Stage 2 shot model (SCRUM-988), laid out like the play-type tab.

"use client";

import React, { useEffect, useState } from "react";
import { ModelSummaryView } from "../../recommendation/_components/ContextModelSummaryPanel";
import { fetchContextModelSummary, type ContextModelSummary } from "../../../services/recommendation";
import {
  fetchContextModelMetrics,
  type ContextModelMetrics,
} from "../../../services/analytics";
import styles from "./ModelMetrics.module.css";

type Evaluation = ContextModelMetrics["holdout"];

const NO_MODEL = "overall make rate (no model)";
const SHOT_ONLY = "shot only (no game context)";
const WITH_CONTEXT = "shot + game context (Stage 2)";

const SUBSET_LABELS: Record<string, string> = {
  all: "All shots",
  "clutch (Q4/OT, last 5 min, within 5)": "Clutch (Q4/OT, last 5 min, within 5)",
  "last 2 min, trailing": "Last 2 min, trailing",
};

const num = (value: number | null | undefined, digits = 4) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : value.toFixed(digits);
const signed = (value: number, digits = 4) => `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

/** One season's scores in a single table: one row per group of shots. */
export function EvaluationTables({ evaluation, title }: { evaluation: Evaluation; title: string }) {
  return <section className={styles.detail} aria-label={`${title} scores`}>
    <h2 className={styles.sectionTitle}>{title}</h2>
    <div className={styles.tableScroll} tabIndex={0} role="region" aria-label={`${title} table`}>
      <table className="table">
        <caption>Log loss: lower is better. AUC: higher is better.</caption>
        <thead>
          <tr>
            <th scope="col">Shots</th>
            <th scope="col">Count</th>
            <th scope="col">No model</th>
            <th scope="col">Shot only</th>
            <th scope="col">Shot + game context (Stage 2)</th>
            <th scope="col">Stage 2 AUC</th>
            <th scope="col">Gain from game context</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(evaluation.subsets).map(([subset, scores]) => {
            const gain = scores.log_loss_gain_from_context;
            return <tr key={subset}>
              <th scope="row">{SUBSET_LABELS[subset] ?? subset}</th>
              <td>{scores[WITH_CONTEXT].shots.toLocaleString()}</td>
              <td>{num(scores[NO_MODEL].log_loss)}</td>
              <td>{num(scores[SHOT_ONLY].log_loss)}</td>
              <td><strong>{num(scores[WITH_CONTEXT].log_loss)}</strong></td>
              <td>{num(scores[WITH_CONTEXT].auc, 3)}</td>
              <td data-testid="context-gain">{gain ? <>{signed(gain.mean)} log loss<br />
                <small>95% interval {signed(gain.ci95[0])} to {signed(gain.ci95[1])}, {gain.games.toLocaleString()} games resampled</small></> : "—"}</td>
            </tr>;
          })}
        </tbody>
      </table>
    </div>
    {evaluation.points_per_shot_by_situation.length ? <div className={styles.tableScroll} tabIndex={0} role="region" aria-label={`${title} points per shot`}>
      <table className="table">
        <caption>Points per shot by game situation: what happened and what the model expected.</caption>
        <thead><tr><th scope="col">Situation</th><th scope="col">Shots</th><th scope="col">Observed</th>
          <th scope="col">Predicted</th></tr></thead>
        <tbody>
          {evaluation.points_per_shot_by_situation.map(row => <tr key={row.situation}>
            <th scope="row">{row.situation}</th><td>{row.shots.toLocaleString()}</td>
            <td>{num(row.observed, 3)}</td><td>{num(row.predicted, 3)}</td>
          </tr>)}
        </tbody>
      </table>
    </div> : null}
  </section>;
}

/** Test log loss of every candidate, lowest first, as bars like the play-type RMSE chart. */
export function LogLossBars({ summary }: { summary: ContextModelSummary }) {
  const ranked = [...summary.candidates].filter(c => Number.isFinite(c.test_log_loss)).sort((a, b) => a.test_log_loss - b.test_log_loss);
  const max = Math.max(0, ...ranked.map(c => c.test_log_loss));
  if (!ranked.length) return null;
  return <section className={styles.result} aria-labelledby="shot-logloss-title">
    <div className={styles.resultHead}>
      <h2 id="shot-logloss-title" className={styles.sectionTitle}>Shot Make Prediction Log Loss</h2>
    </div>
    <div className={styles.chart} role="group" aria-label="Test log loss by model">
      <p>Tested on {summary.test_season}, a season the models never saw.</p>
      <ul>{ranked.map(c => <li key={c.model} data-leading={c.model === summary.chosen_model}>
        <span>{c.model}</span>
        <span className={styles.track} aria-hidden="true"><span style={{ width: `${max > 0 ? (c.test_log_loss / max) * 100 : 0}%` }} /></span>
        <span className={styles.value}>{c.test_log_loss.toFixed(4)}</span>
      </li>)}</ul>
    </div>
  </section>;
}

/** Shows how the Stage 2 shot model scored on a season it never saw, and on the season in progress. */
export default function ContextModelPanel() {
  const [report, setReport] = useState<ContextModelMetrics | null>(null);
  const [summary, setSummary] = useState<ContextModelSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setReport(null);
    setSummary(null);
    setError(null);
    fetchContextModelMetrics(controller.signal).then(result => {
      if (!controller.signal.aborted) setReport(result);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "Unable to load the context model metrics.");
    });
    fetchContextModelSummary(controller.signal).then(result => {
      if (!controller.signal.aborted) setSummary(result);
    }).catch(() => { /* The model comparison is optional; the holdout table still shows. */ });
    return () => controller.abort();
  }, [attempt]);

  return <section aria-label="Shot model metrics" className={styles.panel}>
    {error ? <div role="alert" className={styles.empty}><p>{error}</p>
      <button type="button" className="btn" onClick={() => setAttempt(value => value + 1)}>Retry</button></div> : null}
    {!report && !error ? <p className={styles.empty} role="status">Loading the shot model metrics…</p> : null}
    {summary ? <LogLossBars summary={summary} /> : null}
    {summary ? <ModelSummaryView data={summary} /> : null}
    {report ? <>
      <EvaluationTables evaluation={report.holdout} title={`Holdout season ${report.holdout.season}`} />
      {report.season_in_progress ? <EvaluationTables evaluation={report.season_in_progress}
        title={`Season in progress ${report.season_in_progress.season} (accuracy check only)`} /> : null}
      <p className={styles.note}>Trained on {report.train_seasons.join(", ")}; tested on {report.test_season}. The gain is the
        average drop in log loss per shot when game context is added. A 95% interval above zero means the improvement is not chance.</p>
    </> : null}
  </section>;
}
