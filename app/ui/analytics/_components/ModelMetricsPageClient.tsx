"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { fetchModelMetrics, type ModelMetricsResponse } from "../../../services/analytics";
import { fetchMetaOptions, fetchTeamPlaytypesPreview } from "../../../services/dataExplorer";
import { recommendationSeasonsOf } from "../../../infrastructure/api-client";
import { LatestRequest } from "../../../infrastructure/latest-request";
import { lowestOffenceLift, teamOffences, type TeamOffence } from "../../../domain/offence-scale";
import { rmseBarWidths } from "./rmse-bars";
import styles from "./ModelMetrics.module.css";

type MetricsRow = ModelMetricsResponse["metrics"][number];

/** Season folds used for the holdout; fixed so every reading uses the same split. */
export const SEASON_FOLDS = 5;
/** A team gets about 100 possessions a game, so errors are shown per 100 possessions. */
const POSSESSIONS = 100;

function score(value: number | null, digits = 3) {
  return value !== null && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function modelName(name: string) {
  if (name === "RandomForest") return "Random Forest";
  if (name === "GradientBoosting") return "Gradient Boosting";
  return name;
}

function hasErrorScore(row: MetricsRow) {
  return Number.isFinite(row.RMSE_mean) && row.RMSE_mean >= 0;
}

/** Each team's recorded offence in the latest completed season, used to give the gap a basketball scale. */
function useLeagueOffences() {
  const [offences, setOffences] = useState<{ season: string; teams: TeamOffence[] } | null>(null);
  useEffect(() => {
    let alive = true;
    (async () => {
      const meta = await fetchMetaOptions();
      const seasons = recommendationSeasonsOf(meta);
      const season = seasons[seasons.length - 1];
      if (!season) return;
      const result = await fetchTeamPlaytypesPreview({ season, side: "offense", limit: 10000 });
      if (alive) setOffences({ season, teams: teamOffences(result.rows ?? []) });
    })().catch(() => { /* The scale sentence is optional; the comparison still shows. */ });
    return () => { alive = false; };
  }, []);
  return offences;
}

export function CompareModels({ rows, offences }: { rows: MetricsRow[]; offences?: { season: string; teams: TeamOffence[] } | null }) {
  const [modelA, setModelA] = useState("");
  const [modelB, setModelB] = useState("");
  const valid = rows.filter(hasErrorScore);
  const baseline = valid.find(row => /baseline/i.test(row.model));
  const a = valid.find(row => row.model === modelA) ?? valid[0];
  const b = valid.find(row => row.model === modelB) ?? baseline ?? valid[valid.length - 1];
  if (!a || !b) return null;

  const difference = Math.abs(b.RMSE_mean - a.RMSE_mean);
  const better = a.RMSE_mean <= b.RMSE_mean ? a : b;
  const worse = better === a ? b : a;
  const points = difference * POSSESSIONS;
  const lift = offences ? lowestOffenceLift(offences.teams, points) : null;

  return <section className={styles.detail} aria-labelledby="compare-models-title">
    <h2 id="compare-models-title" className={styles.sectionTitle}>Compare models on a 100-possession scale (points)</h2>
    <div className={styles.compareInputs}>
      <label>Model A<select value={a.model} onChange={e => setModelA(e.target.value)}>
        {valid.map(row => <option key={row.model} value={row.model}>{modelName(row.model)}</option>)}
      </select></label>
      <label>Model B<select value={b.model} onChange={e => setModelB(e.target.value)}>
        {valid.map(row => <option key={row.model} value={row.model}>{modelName(row.model)}</option>)}
      </select></label>
    </div>
    <p className={styles.bigSentence} aria-live="polite">{difference === 0
      ? "These models have the same holdout error."
      : <>Over 100 possessions, {modelName(better.model)}&apos;s estimates are off by {score(points, 2)} fewer points than {modelName(worse.model)}&apos;s
        {worse.RMSE_mean > 0 && <> ({score(100 * difference / worse.RMSE_mean, 1)}% less error)</>}.</>}</p>
    <p className={styles.note}>A team gets about 100 possessions in a game, so this is roughly one game&apos;s worth of possessions.
      {lift ? <> For scale: in {offences!.season}, {score(points, 2)} more points per 100 possessions would move the league&apos;s
        lowest-scoring offence ({lift.team}, {score(lift.from, 1)}) to {score(lift.to, 1)}, about {ordinal(lift.toRank)} of {lift.teams}.</> : null}</p>
  </section>;
}

function ordinal(n: number) {
  const s = ["th", "st", "nd", "rd"], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

export function HoldoutResults({ data, offences }: { data: ModelMetricsResponse; offences?: { season: string; teams: TeamOffence[] } | null }) {
  // Keep the table in backend order. Ranking the chart is presentation only.
  const ranked = [...data.metrics].sort((a, b) =>
    (hasErrorScore(a) ? a.RMSE_mean : Infinity) - (hasErrorScore(b) ? b.RMSE_mean : Infinity));
  const best = ranked.find(hasErrorScore);
  const bars = rmseBarWidths(ranked);

  if (!ranked.length) return <p role="status" className={styles.empty}>No models returned scores for these season folds.</p>;

  return <>
    <section className={styles.result} aria-labelledby="holdout-result-title">
      <div className={styles.resultHead}>
        <h2 id="holdout-result-title" className={styles.sectionTitle}>PPP Prediction RMSE</h2>
      </div>
      <div className={styles.chart} role="group" aria-label="Mean error by model">
        <p>Mean error across {data.n_splits} season folds.</p>
        <ul>{bars.map(bar => {
          const row = ranked.find(item => item.model === bar.model)!;
          return <li key={bar.model} data-leading={bar.widthPct !== null && row.RMSE_mean === best?.RMSE_mean}>
            <span>{modelName(row.model)}</span>
            <span className={styles.track} aria-hidden="true">{bar.widthPct !== null && <span style={{ width: `${bar.widthPct}%` }} />}</span>
            <span className={styles.value}>{bar.widthPct !== null ? score(row.RMSE_mean, 4) : "—"}</span>
          </li>;
        })}</ul>
      </div>
    </section>

    <section className={styles.detail} aria-labelledby="metrics-table-title">
      <h2 id="metrics-table-title" className={styles.sectionTitle}>Model Metrics Table</h2>
      <div className={styles.tableScroll} role="region" aria-label="Model metrics table" tabIndex={0}>
        <table className="table">
          <thead><tr><th scope="col">Model</th><th scope="col">RMSE (PPP)</th><th scope="col">MAE (PPP)</th></tr></thead>
          <tbody>{data.metrics.map(row => <tr key={row.model}>
            <th scope="row">{modelName(row.model)}</th>
            <td>{score(row.RMSE_mean)} ± {score(row.RMSE_std)}</td>
            <td>{score(row.MAE_mean)} ± {score(row.MAE_std)}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </section>

    <CompareModels rows={ranked} offences={offences} />
  </>;
}

export default function ModelMetricsPage() {
  const nSplits = SEASON_FOLDS;
  const [data, setData] = useState<ModelMetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const request = useRef(new LatestRequest());
  const offences = useLeagueOffences();

  const load = useCallback(() => request.current.run(String(nSplits), () => fetchModelMetrics(nSplits), {
    start: () => { setError(null); setData(null); },
    success: result => {
      if (result.n_splits === nSplits) setData(result);
      else setError("The report returned a different fold count. Run the comparison again.");
    },
    error: reason => setError(reason instanceof Error ? reason.message : "The holdout scores could not be loaded."),
    settled: () => {},
  }), [nSplits]);

  useEffect(() => {
    if (data?.n_splits !== nSplits) void load();
  }, [nSplits, data?.n_splits, load]);

  return <section aria-label="Play-type model metrics" className={styles.panel}>
    {error ?
      <div role="alert" className={styles.empty}><p>{error}</p><button type="button" className="btn" onClick={load}>Retry holdout</button></div>
      : data?.n_splits === nSplits ? <HoldoutResults data={data} offences={offences} />
      : <p role="status" className={styles.empty}>Calculating holdout scores…</p>}
  </section>;
}
