"use client";

import Link from "next/link";
import React, { useEffect, useState } from "react";
import styles from "../../data-explorer/AnalystWorkspace.module.css";
import { fetchShotMlAnalysis } from "../../../services/shotAnalysis";
import type { ShotAnalysis } from "../../../domain/shot-analysis";

const value = (n: number | null | undefined, digits = 0) => n == null || !Number.isFinite(n) ? "Unavailable" : n.toLocaleString(undefined, { maximumFractionDigits: digits });

const SHOT_INPUT_NAMES: Record<string, string> = {
  TEAM_ABBR: "Shooting team", OPP_ABBR: "Opponent", HOME_FLAG: "Home or away", PERIOD: "Period",
  SHOT_TYPE: "Shot type", ZONE: "Court zone", CLOCK_SEC: "Time left in period", MARGIN: "Score margin",
  DIST: "Shot distance", ANGLE: "Shot angle", X: "Court X", Y: "Court Y", POINTS: "Points per shot",
};
const inputName = (key: string) => SHOT_INPUT_NAMES[key] ?? key;


export function ShotAnalysisResults({ data }: { data: ShotAnalysis }) {
  return <>
    <section className="card">
      <h2>Shot sample</h2>
      <p>{value(data.dataset.rows_used)} sampled shot attempts · {value(data.dataset.n_games)} games · {value(data.dataset.n_seasons)} seasons</p>
      <p className={styles.notice}>These shots already have a location and type. Explore which inputs line up with points scored, or <Link href="/model-metrics?dataset=shots">check prediction error in Model Metrics</Link>.</p>
    </section>
    <details className="card">
      <summary>Analysis details</summary>
      <dl>
        <dt>Outcome</dt><dd>{data.dataset.feature_spec.target ? inputName(data.dataset.feature_spec.target) : "Unavailable"}</dd>
        <dt>Numeric inputs</dt><dd>{data.dataset.feature_spec.numeric.map(inputName).join(", ") || "Unavailable"}</dd>
        <dt>Categorical inputs</dt><dd>{data.dataset.feature_spec.categorical.map(inputName).join(", ") || "Unavailable"}</dd>
      </dl>
      {data.dataset.notes.map((note, index) => <p key={index} className="muted">{note}</p>)}
    </details>
    <details className="card">
      <summary>Missing values</summary>
      {Object.keys(data.eda.missing_counts).length ? <table className="table"><thead><tr><th>Input</th><th>Missing rows</th></tr></thead><tbody>
        {Object.entries(data.eda.missing_counts).map(([name, count]) => <tr key={name}><th scope="row">{inputName(name)}</th><td>{value(count)}</td></tr>)}
      </tbody></table> : <p>Missing-value counts are unavailable in this saved result.</p>}
    </details>
    <details className="card">
      <summary>Input correlations</summary>
      <h3>Correlation with points</h3>
      {data.feature_target_corr.length ? <table className="table"><thead><tr><th>Input</th><th>Correlation</th></tr></thead><tbody>
        {data.feature_target_corr.map(row => <tr key={row.feature}><th scope="row">{inputName(row.feature)}</th><td>{value(row.corr, 4)}</td></tr>)}
      </tbody></table> : <p>Input correlations are unavailable in this saved result.</p>}
      <h3>Correlation matrix</h3>
      {data.correlations.labels.length ? <div style={{ overflowX: "auto" }}><table className="table">
        <thead><tr><th>Input</th>{data.correlations.labels.map(label => <th key={label} scope="col">{inputName(label)}</th>)}</tr></thead>
        <tbody>{data.correlations.labels.map((label, i) => <tr key={label}><th scope="row">{inputName(label)}</th>{data.correlations.labels.map((column, j) => <td key={column}>{value(data.correlations.matrix[i]?.[j], 3)}</td>)}</tr>)}</tbody>
      </table></div> : <p>The correlation matrix is unavailable in this saved result.</p>}
    </details>
    <details className="card">
      <summary>Feature scores</summary>
      {data.feature_selection ? <>
        <p>{data.feature_selection.method}. Selected input count: {value(data.feature_selection.k)}.</p>
        <table className="table"><thead><tr><th>Input</th><th>Score</th></tr></thead><tbody>
          {data.feature_selection.scores.map(row => <tr key={row.feature}><th scope="row">{inputName(row.feature)}</th><td>{value(row.score, 4)}</td></tr>)}
        </tbody></table>
      </> : <p>Feature scores are unavailable in this saved result.</p>}
      <p className="muted">A higher score indicates a stronger linear association with points in this sample.</p>
    </details>
  </>;
}

export default function ShotStatisticalAnalysis() {
  const [data, setData] = useState<ShotAnalysis | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    fetchShotMlAnalysis().then(result => { if (active) setData(result); }).catch(reason => {
      if (active) setError(reason instanceof Error ? reason.message : "The saved analysis could not be loaded.");
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [attempt]);
  if (loading) return <p className="card muted" role="status">Loading shot analysis…</p>;
  if (error) return <section className="card" role="alert"><h2>Shot analysis unavailable</h2><p>{error}</p>
    <button type="button" className="btn btn--secondary" onClick={() => {
      setLoading(true); setError(null); setAttempt(previous => previous + 1);
    }}>Try again</button>
  </section>;
  return data ? <ShotAnalysisResults data={data} /> : null;
}
