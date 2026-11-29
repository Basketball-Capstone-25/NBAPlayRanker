// Holdout evidence for the Context ML Stage 2 shot model (SCRUM-988).

"use client";

import React, { useEffect, useState } from "react";
import ContextModelSummaryPanel from "../../recommendation/_components/ContextModelSummaryPanel";
import {
  fetchContextModelMetrics,
  type ContextModelMetrics,
} from "../../../services/analytics";

type Evaluation = ContextModelMetrics["holdout"];

const MODELS = [
  ["overall make rate (no model)", "Overall make rate (no model)"],
  ["shot only (no game context)", "Shot only (no game context)"],
  ["shot + game context (Stage 2)", "Shot + game context (Stage 2)"],
] as const;

const num = (value: number | null | undefined, digits = 4) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : value.toFixed(digits);
const signed = (value: number, digits = 4) => `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;

/** One season's scores: each subset of shots, the three models and the gain from game context. */
export function EvaluationTables({ evaluation, title }: { evaluation: Evaluation; title: string }) {
  return <>
    <h3>{title}</h3>
    <div className="tableWrap" tabIndex={0} role="region" aria-label={`${title} scores`}>
      <table>
        <caption>Lower log loss and Brier score are better; higher AUC is better.</caption>
        <thead>
          <tr><th scope="col">Shots</th><th scope="col">Model</th><th scope="col">Log loss</th>
            <th scope="col">Brier</th><th scope="col">AUC</th></tr>
        </thead>
        {Object.entries(evaluation.subsets).map(([subset, scores]) => <tbody key={subset}>
          {MODELS.map(([key, label], index) => <tr key={key}>
            {index === 0 ? <th scope="rowgroup" rowSpan={MODELS.length + 1}>{subset}<br />
              <small>{scores[key].shots.toLocaleString()} shots</small></th> : null}
            <th scope="row">{label}</th>
            <td>{num(scores[key].log_loss)}</td><td>{num(scores[key].brier)}</td><td>{num(scores[key].auc, 3)}</td>
          </tr>)}
          {scores.log_loss_gain_from_context ? <tr>
            <th scope="row">Gain from game context</th>
            <td colSpan={3} data-testid="context-gain">
              {signed(scores.log_loss_gain_from_context.mean)} log loss (95% interval{" "}
              {signed(scores.log_loss_gain_from_context.ci95[0])} to {signed(scores.log_loss_gain_from_context.ci95[1])},
              {" "}{scores.log_loss_gain_from_context.games.toLocaleString()} games resampled)
            </td>
          </tr> : null}
        </tbody>)}
      </table>
    </div>
    <div className="tableWrap" tabIndex={0} role="region" aria-label={`${title} points per shot`}>
      <table>
        <caption>Points per shot: what happened and what the model expected, by game situation.</caption>
        <thead><tr><th scope="col">Situation</th><th scope="col">Shots</th><th scope="col">Observed</th>
          <th scope="col">Predicted</th></tr></thead>
        <tbody>
          {evaluation.points_per_shot_by_situation.map(row => <tr key={row.situation}>
            <th scope="row">{row.situation}</th><td>{row.shots.toLocaleString()}</td>
            <td>{num(row.observed, 3)}</td><td>{num(row.predicted, 3)}</td>
          </tr>)}
        </tbody>
      </table>
    </div>
  </>;
}

/** Shows how the Stage 2 shot model scored on a season it never saw, and on the season in progress. */
export default function ContextModelPanel() {
  const [report, setReport] = useState<ContextModelMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setReport(null);
    setError(null);
    fetchContextModelMetrics(controller.signal).then(result => {
      if (!controller.signal.aborted) setReport(result);
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "Unable to load the context model metrics.");
    });
    return () => controller.abort();
  }, [attempt]);

  return <section aria-labelledby="context-model-heading">
    <h2 id="context-model-heading">Context model (Stage 2)</h2>
    <p className="muted">Context ML is a stacked model. Stage 1 predicts each play type&apos;s points per possession
      for the matchup. Stage 2 is a gradient-boosting model of whether a shot is made, given the shot and the game
      situation; it rescales Stage 1 for the chosen situation. No hand-set weights are used.</p>
    {error ? <div role="alert"><p>{error}</p>
      <button type="button" className="btn" onClick={() => setAttempt(value => value + 1)}>Retry</button></div> : null}
    {!report && !error ? <p className="muted" role="status">Loading the context model metrics…</p> : null}
    {report ? <>
      <p>Trained on {report.train_seasons.join(", ")}; tested on {report.test_season}, which it never saw.
        The model used in the app is refitted on {(report.lookup_table_trained_on ?? report.train_seasons).join(", ")}.</p>
      <EvaluationTables evaluation={report.holdout} title={`Holdout season ${report.holdout.season}`} />
      {report.season_in_progress ? <EvaluationTables evaluation={report.season_in_progress}
        title={`Season in progress ${report.season_in_progress.season} (accuracy check only)`} /> : null}
      <p className="muted">The gain is the average drop in log loss per shot when game context is added. Its
        interval comes from resampling whole games, so a range above zero means the improvement is not chance.</p>
    </> : null}
    {/* How the Stage 2 model was chosen and what drives it (the notebook has the full walk-through). */}
    <div style={{ marginTop: 16 }}><ContextModelSummaryPanel /></div>
  </section>;
}
