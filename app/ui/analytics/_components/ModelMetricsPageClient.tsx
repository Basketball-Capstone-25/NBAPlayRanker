"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { fetchModelMetrics, type ModelMetricsResponse } from "../../../services/analytics";
import { LatestRequest } from "../../../infrastructure/latest-request";
import { metricsReport } from "../../../infrastructure/report-export";
import ReportExport from "../../_shared/components/ReportExport";
import CalibrationPanel from "./CalibrationPanel";
import { rmseBarWidths } from "./rmse-bars";
import styles from "./ModelMetrics.module.css";

type MetricsRow = ModelMetricsResponse["metrics"][number];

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

function CompareErrors({ rows }: { rows: MetricsRow[] }) {
  const [modelA, setModelA] = useState("");
  const [modelB, setModelB] = useState("");
  const [possessions, setPossessions] = useState("100");
  const valid = rows.filter(hasErrorScore);
  const baseline = valid.find(row => /baseline/i.test(row.model));
  const a = valid.find(row => row.model === modelA) ?? valid[0];
  const b = valid.find(row => row.model === modelB) ?? baseline ?? valid[valid.length - 1];
  if (!a || !b) return null;

  const count = Number(possessions);
  const validCount = Number.isInteger(count) && count >= 50 && count <= 200;
  const difference = Math.abs(b.RMSE_mean - a.RMSE_mean);
  const direction = a.RMSE_mean < b.RMSE_mean ? "less" : "more";

  return <details className={styles.detail}>
    <summary>Compare two models in points</summary>
    <div className={styles.compareInputs}>
      <label>Model A<select value={a.model} onChange={e => setModelA(e.target.value)}>
        {valid.map(row => <option key={row.model} value={row.model}>{modelName(row.model)}</option>)}
      </select></label>
      <label>Model B<select value={b.model} onChange={e => setModelB(e.target.value)}>
        {valid.map(row => <option key={row.model} value={row.model}>{modelName(row.model)}</option>)}
      </select></label>
      <label>Possessions<input type="number" min={50} max={200} step={1} value={possessions}
        onChange={e => setPossessions(e.target.value)} /></label>
    </div>
    <div className={styles.actions}>
      <button type="button" className="btn" onClick={() => { setModelA(b.model); setModelB(a.model); }}>Swap</button>
      {baseline && <button type="button" className="btn" onClick={() => { setModelA(valid[0].model); setModelB(baseline.model); }}>
        Compare vs Baseline
      </button>}
    </div>
    <p aria-live="polite">{!validCount ? "Enter a whole number from 50 to 200 possessions."
      : difference === 0 ? "These selections have the same holdout error."
      : <><strong>{modelName(a.model)}</strong> has {score(difference, 4)} PPP {direction} error than {modelName(b.model)}
        {b.RMSE_mean > 0 && <> ({score(100 * difference / b.RMSE_mean, 1)}%)</>}. On a {count}-possession scale,
        that error gap is {score(difference * count, 2)} points.</>}</p>
    {validCount && difference > 0 && count !== 100 && <p className={styles.note}>Equivalent to {score(difference * 100, 2)} points of difference per 100 possessions.</p>}
  </details>;
}

export function HoldoutResults({ data }: { data: ModelMetricsResponse }) {
  // Keep the exported table in backend order. Ranking the chart is presentation only.
  const ranked = [...data.metrics].sort((a, b) =>
    (hasErrorScore(a) ? a.RMSE_mean : Infinity) - (hasErrorScore(b) ? b.RMSE_mean : Infinity));
  const best = ranked.find(hasErrorScore);
  const leaders = best ? ranked.filter(row => row.RMSE_mean === best.RMSE_mean) : [];
  const bars = rmseBarWidths(ranked);

  if (!ranked.length) return <p role="status" className={styles.empty}>No models returned scores for these season folds.</p>;

  return <>
    <section className={styles.result} aria-labelledby="holdout-result-title">
      <div className={styles.resultHead}>
        <div>
          <h2 id="holdout-result-title">{leaders.length > 1 ? "Joint lowest holdout error" : "Lowest holdout error"}</h2>
          <p className={styles.leader}>{best ? leaders.map(row => modelName(row.model)).join(" · ") : "Unavailable"}</p>
        </div>
        {best && <p className={styles.score}><strong>{score(best.RMSE_mean, 4)}</strong><span>RMSE · points per possession</span></p>}
      </div>
      <div className={styles.chart} role="group" aria-label="Mean error by model">
        <p>Mean error across {data.n_splits} season folds. Shorter bars mean closer estimates.</p>
        <ul>{bars.map(bar => {
          const row = ranked.find(item => item.model === bar.model)!;
          return <li key={bar.model} data-leading={bar.widthPct !== null && row.RMSE_mean === best?.RMSE_mean}>
            <span>{modelName(row.model)}</span>
            <span className={styles.track} aria-hidden="true">{bar.widthPct !== null && <span style={{ width: `${bar.widthPct}%` }} />}</span>
            <span className={styles.value}>{bar.widthPct !== null ? score(row.RMSE_mean, 4) : "—"}</span>
          </li>;
        })}</ul>
      </div>
      <div className={styles.method}>
        <p>Holdout keeps settings fixed. Models train on earlier seasons and estimate PPP using stats from the season being scored.</p>
        <Link href="/statistical-analysis?dataset=synergy&view=tuning">See which settings performed best in tuning →</Link>
      </div>
    </section>

    <details className={styles.detail}>
      <summary>Full holdout table and export</summary>
      <div className={styles.tableScroll} role="region" aria-label="Holdout error table" tabIndex={0}>
        <table className="table">
          <caption>Mean ± standard deviation across season folds</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">RMSE (PPP)</th><th scope="col">MAE (PPP)</th><th scope="col">R²</th></tr></thead>
          <tbody>{data.metrics.map(row => <tr key={row.model}>
            <th scope="row">{modelName(row.model)}</th>
            <td>{score(row.RMSE_mean)} ± {score(row.RMSE_std)}</td>
            <td>{score(row.MAE_mean)} ± {score(row.MAE_std)}</td>
            <td>{score(row.R2_mean)} ± {score(row.R2_std)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className={styles.note}>RMSE gives larger misses more weight. MAE is the average absolute miss. R² measures the share of variation explained.</p>
      <ReportExport payload={metricsReport(data)} />
    </details>

    <CompareErrors rows={ranked} />

    <details className={styles.detail}>
      <summary>Random Forest vs league baseline</summary>
      <p>The baseline uses the league’s PPP for that play type and season. The paired t-test compares its error with Random Forest across the same season folds.</p>
      <dl className={styles.paired}><div><dt>t statistic</dt><dd>{score(data.rf_vs_baseline_t)}</dd></div>
        <div><dt>p-value</dt><dd>{data.rf_vs_baseline_p !== null && data.rf_vs_baseline_p < 0.0001 ? "<0.0001" : score(data.rf_vs_baseline_p, 4)}</dd></div></dl>
    </details>
  </>;
}

export default function ModelMetricsPage() {
  const [view, setView] = useState<"holdout" | "calibration">("holdout");
  const [nSplits, setNSplits] = useState(5);
  const [data, setData] = useState<ModelMetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const request = useRef(new LatestRequest());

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
    if (view === "holdout" && data?.n_splits !== nSplits) void load();
  }, [view, nSplits, data?.n_splits, load]);

  return <section aria-label="Play-type model metrics" className={styles.panel}>
    <div className={styles.controls}>
      <div className={styles.switches} role="group" aria-label="Play-type evaluation">
        <button type="button" aria-pressed={view === "holdout"} onClick={() => setView("holdout")}>Season holdout</button>
        <button type="button" aria-pressed={view === "calibration"} onClick={() => setView("calibration")}>Calibration</button>
      </div>
      <label className={styles.folds}>Season folds
        <select value={nSplits} onChange={e => { setError(null); setNSplits(Number(e.target.value)); }}>
          {[3, 4, 5, 6].map(n => <option key={n} value={n}>{n}</option>)}
        </select>
      </label>
    </div>
    {view === "calibration" ? <CalibrationPanel nSplits={nSplits} /> : error ?
      <div role="alert" className={styles.empty}><p>{error}</p><button type="button" className="btn" onClick={load}>Retry holdout</button></div>
      : data?.n_splits === nSplits ? <HoldoutResults data={data} />
      : <p role="status" className={styles.empty}>Calculating holdout scores…</p>}
  </section>;
}
