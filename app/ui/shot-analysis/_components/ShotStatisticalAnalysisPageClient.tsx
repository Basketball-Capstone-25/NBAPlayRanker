// How the shot model was built (sample, missing values, correlations, feature scores), shown on Shot Model Metrics.

"use client";

import React, { useEffect, useState } from "react";
import styles from "../../data-explorer/AnalystWorkspace.module.css";
import { fetchShotMlAnalysis } from "../../../services/shotAnalysis";
import type { ShotAnalysis } from "../../../domain/shot-analysis";

const value = (n: number | null | undefined, digits = 0) => n == null || !Number.isFinite(n) ? "Unavailable" : n.toLocaleString(undefined, { maximumFractionDigits: digits });

/** How the shot model was built: the sample, then missing values, correlations and feature scores in collapsed sections. */
export function ShotAnalysisResults({ data }: { data: ShotAnalysis }) {
  return <>
    <section className="card">
      <h2>How the model was built</h2>
      <p>{value(data.dataset.rows_used)} sampled shot attempts · {value(data.dataset.n_games)} games · {value(data.dataset.n_seasons)} seasons</p>
      <p className={styles.notice}>Each shot has a known location and type. This is not a pre-possession forecast.</p>
    </section>
    <details className="card">
      <summary>Analysis details</summary>
      <p>Target: {data.dataset.feature_spec.target ?? "Unavailable"}. Numeric inputs: {data.dataset.feature_spec.numeric.join(", ") || "Unavailable"}.</p>
      {data.dataset.notes.map((note, index) => <p key={index} className="muted">{note}</p>)}
    </details>
    <details className="card">
      <summary>Missing values</summary>
      {Object.keys(data.eda.missing_counts).length ? <table className="table"><thead><tr><th>Input</th><th>Missing rows</th></tr></thead><tbody>
        {Object.entries(data.eda.missing_counts).map(([name, count]) => <tr key={name}><td>{name}</td><td>{value(count)}</td></tr>)}
      </tbody></table> : <p>Missing-value counts are unavailable in this saved result.</p>}
    </details>
    <details className="card">
      <summary>Input correlations</summary>
      <h3>Correlation with points</h3>
      {data.feature_target_corr.length ? <table className="table"><thead><tr><th>Input</th><th>Correlation</th></tr></thead><tbody>
        {data.feature_target_corr.map(row => <tr key={row.feature}><td>{row.feature}</td><td>{value(row.corr, 4)}</td></tr>)}
      </tbody></table> : <p>Input correlations are unavailable in this saved result.</p>}
      <h3>Correlation matrix</h3>
      {data.correlations.labels.length ? <div style={{ overflowX: "auto" }}><table className="table">
        <thead><tr><th>Input</th>{data.correlations.labels.map(label => <th key={label}>{label}</th>)}</tr></thead>
        <tbody>{data.correlations.labels.map((label, i) => <tr key={label}><th>{label}</th>{data.correlations.labels.map((column, j) => <td key={column}>{value(data.correlations.matrix[i]?.[j], 3)}</td>)}</tr>)}</tbody>
      </table></div> : <p>The correlation matrix is unavailable in this saved result.</p>}
    </details>
    <details className="card">
      <summary>Feature scores</summary>
      {data.feature_selection ? <>
        <p>{data.feature_selection.method}. Selected input count: {value(data.feature_selection.k)}.</p>
        <table className="table"><thead><tr><th>Input</th><th>Score</th></tr></thead><tbody>
          {data.feature_selection.scores.map(row => <tr key={row.feature}><td>{row.feature}</td><td>{value(row.score, 4)}</td></tr>)}
        </tbody></table>
      </> : <p>Feature scores are unavailable in this saved result.</p>}
      <p className="muted">Correlation filtering, recursive feature elimination and tuned model comparisons are not included in this analysis.</p>
    </details>
  </>;
}

/** Loads the saved analysis for the Shot Model Metrics page; ignores a reply that arrives after leaving. */
export default function ShotModelBuildSection() {
  const [data, setData] = useState<ShotAnalysis | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    fetchShotMlAnalysis().then(result => { if (active) setData(result); }).catch(reason => {
      if (active) setError(reason instanceof Error ? reason.message : "The saved analysis could not be loaded.");
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);
  if (loading) return <p className="card muted" role="status">Loading how the model was built…</p>;
  if (error) return <section className="card" role="alert"><h2>Model build details unavailable</h2><p>{error}</p></section>;
  return data ? <ShotAnalysisResults data={data} /> : null;
}
