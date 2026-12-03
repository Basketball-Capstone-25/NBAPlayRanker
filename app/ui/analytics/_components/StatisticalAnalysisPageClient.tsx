// Statistical analysis page UI.
"use client";

import Link from "next/link";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import styles from "../../data-explorer/AnalystWorkspace.module.css";
import { fetchMlAnalysis } from "../../../services/analytics";

type CorrMatrix = { labels: string[]; matrix: number[][] };

type TargetCorrRow = { feature: string; corr: number; abs: number };

type TuningResult = { best_rmse: number | null; best_params: Record<string, number | null> };
type Tuning = {
  cv: string;
  features_used: string[];
  ridge: TuningResult | null;
  random_forest: TuningResult | null;
  gradient_boosting: TuningResult | null;
};

type MlAnalysisResponse = {
  dataset: {
    rows_after_filters: number;
    min_poss_filter: number;
    n_seasons: number;
    seasons: string[];
    n_teams: number;
    n_play_types: number;
    feature_cols: string[];
    target_col: string;
  };
  eda: {
    poss: any;
    ppp: any;
    hist_poss: { bins: number[]; counts: number[] };
    hist_ppp: { bins: number[]; counts: number[] };
    missing_counts: Record<string, number>;
  };
  correlations: CorrMatrix;
  target_feature_corr: TargetCorrRow[];
  feature_selection: {
    correlation_filter: { threshold: number; kept: string[]; dropped: string[] };
    select_k_best: { k: number; selected: string[]; scores: { feature: string; score: number }[] };
    rfe: { selected: string[]; ranking: { feature: string; rank: number }[] };
  };
  model_selection: {
    tuning: Tuning;
  };
};

function fmt(n: any, digits = 3) {
  const x = Number(n);
  if (n == null || !Number.isFinite(x)) return "—";
  return x.toFixed(digits);
}

function fmtInt(n: any) {
  const x = Number(n);
  if (n == null || !Number.isFinite(x)) return "—";
  return String(Math.round(x));
}

function clamp01(x: number) {
  return Math.max(0, Math.min(1, x));
}

// ✅ Defensive array normalizer (prevents .length/.map crashes when backend omits arrays)
function asArray<T = any>(v: any): T[] {
  return Array.isArray(v) ? (v as T[]) : [];
}

/**
 * Correlation heatmap cell background:
 * - positive => blue
 * - negative => red
 * - magnitude controls alpha
 */
function corrBg(v: number) {
  const x = Number(v);
  if (!Number.isFinite(x)) return "transparent";
  const a = clamp01(Math.abs(x));
  if (x >= 0) return `rgba(59,130,246, ${0.10 + 0.35 * a})`; // vibrant blue
  return `rgba(239,68,68, ${0.10 + 0.35 * a})`; // vibrant red
}

type TabKey = "eda" | "correlations" | "selection";

/** ===== session cache (fast load without backend) ===== */
const CACHE_PREFIX = "statAnalysis:v2:";

function makeCacheKey(nSplits: number, minPoss: number) {
  return `${CACHE_PREFIX}nSplits=${nSplits}&minPoss=${minPoss}`;
}

type CachePayload = {
  ts: number;
  nSplits: number;
  minPoss: number;
  data: MlAnalysisResponse;
};

function readCache(nSplits: number, minPoss: number): CachePayload | null {
  try {
    const key = makeCacheKey(nSplits, minPoss);
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as CachePayload;
    if (!parsed?.data?.dataset?.target_col) return null;
    return parsed;
  } catch {
    return null;
  }
}

function writeCache(payload: CachePayload) {
  try {
    const key = makeCacheKey(payload.nSplits, payload.minPoss);
    sessionStorage.setItem(key, JSON.stringify(payload));
  } catch {
    // ignore quota / serialization failures
  }
}


/**
 * MiniHistogram
 * -------------
 * Adds two perf/UX upgrades:
 * - Compresses very large histograms down to <= 48 bars (grouped sums)
 * - Slightly more “product” visual with soft gradient
 */
/** Small colored dot for chart legends. */
function dot(color: string): React.CSSProperties {
  return { display: "inline-block", width: 10, height: 10, borderRadius: 999, background: color };
}

/** Bin edges for a histogram given either edges (n + 1 values) or bin centers (n values). */
function binEdges(bins: number[], n: number): number[] {
  if (bins.length === n + 1) return bins.map(Number);
  if (bins.length === n && n > 1) {
    const c = bins.map(Number);
    const edges = [c[0] - (c[1] - c[0]) / 2];
    for (let i = 0; i < n - 1; i++) edges.push((c[i] + c[i + 1]) / 2);
    edges.push(c[n - 1] + (c[n - 1] - c[n - 2]) / 2);
    return edges;
  }
  return Array.from({ length: n + 1 }, (_, i) => i);
}

/** A labeled histogram: bars with x and y axes, axis titles and the share in each bin on hover. */
function Histogram({ title, xLabel, hist, digits }: {
  title: string;
  xLabel: string;
  hist: { bins: number[]; counts: number[] };
  digits: number;
}) {
  const counts = (hist?.counts ?? []).map(c => (Number.isFinite(c) ? Number(c) : 0));
  if (!counts.length) return <div className="kpi"><strong>{title}</strong><p className="muted">No data.</p></div>;
  const edges = binEdges(hist?.bins ?? [], counts.length);
  const total = counts.reduce((a, b) => a + b, 0);
  const max = Math.max(1, ...counts);
  const niceMax = (() => { const step = Math.pow(10, Math.floor(Math.log10(max))); return Math.ceil(max / step) * step; })();
  const W = 520, H = 240, L = 48, R = 12, T = 12, B = 44;
  const plotW = W - L - R, plotH = H - T - B;
  const barW = plotW / counts.length;
  const label = (v: number) => digits === 0 ? Math.round(v).toLocaleString() : v.toFixed(digits);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(f => f * niceMax);
  const xTickIdx = Array.from(new Set([0, Math.round(counts.length / 4), Math.round(counts.length / 2), Math.round((3 * counts.length) / 4), counts.length]));

  return (
    <figure className="kpi" style={{ margin: 0 }}>
      <figcaption style={{ fontWeight: 900, fontSize: 15, color: "rgba(15,23,42,0.92)" }}>{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} histogram, ${total.toLocaleString()} rows`} style={{ width: "100%", height: "auto", marginTop: 8 }}>
        {yTicks.map((v, i) => {
          const y = T + plotH - (v / niceMax) * plotH;
          return <g key={i}>
            <line x1={L} x2={W - R} y1={y} y2={y} stroke="rgba(15,23,42,0.08)" />
            <text x={L - 6} y={y + 4} fontSize="11" textAnchor="end" fill="#5d687e">{Math.round(v).toLocaleString()}</text>
          </g>;
        })}
        {counts.map((c, i) => {
          const h = (c / niceMax) * plotH;
          const pct = total > 0 ? (100 * c) / total : 0;
          return <rect key={i} x={L + i * barW + 1} y={T + plotH - h} width={Math.max(1, barW - 2)} height={h} rx={2} fill="#6d8fd8">
            <title>{`${label(edges[i])}–${label(edges[i + 1])}: ${c.toLocaleString()} rows (${pct.toFixed(1)}%)`}</title>
          </rect>;
        })}
        <line x1={L} x2={W - R} y1={T + plotH} y2={T + plotH} stroke="#94a3b8" />
        {xTickIdx.map(i => <text key={i} x={L + i * barW} y={T + plotH + 16} fontSize="11" textAnchor="middle" fill="#5d687e">{label(edges[i])}</text>)}
        <text x={L + plotW / 2} y={H - 6} fontSize="12" textAnchor="middle" fill="#334155">{xLabel}</text>
        <text x={12} y={T + plotH / 2} fontSize="12" textAnchor="middle" fill="#334155" transform={`rotate(-90 12 ${T + plotH / 2})`}>Rows</text>
      </svg>
    </figure>
  );
}

function TabPill({
  active,
  label,
  onClick,
}: {
  active: boolean;
  label: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      style={{
        padding: "8px 12px",
        borderRadius: 999,
        border: active ? "1px solid rgba(59,130,246,0.45)" : "1px solid rgba(15,23,42,0.10)",
        background: active ? "rgba(59,130,246,0.10)" : "rgba(255,255,255,0.82)",
        cursor: "pointer",
        fontSize: 13,
        fontWeight: active ? 900 : 800,
        color: active ? "rgba(30,64,175,0.95)" : "rgba(15,23,42,0.85)",
        boxShadow: active ? "0 14px 28px rgba(59,130,246,0.10)" : "none",
        userSelect: "none",
      }}
    >
      {label}
    </button>
  );
}

const FEATURE_NAMES: Record<string, string> = {
  POSS: "Possessions", POSS_PCT: "Play frequency", FG_PCT: "Field goal %",
  EFG_PCT: "Effective field goal %", SCORE_POSS_PCT: "Scoring rate",
  TOV_POSS_PCT: "Turnover rate", SF_POSS_PCT: "Shooting foul rate",
  FT_POSS_PCT: "Free throw rate", PLUSONE_POSS_PCT: "And-one rate",
  RELIABILITY_WEIGHT: "Team reliability weight", REL_LEAGUE: "League reliability weight",
};

const TUNING_FAMILIES = [
  { key: "ridge", name: "Ridge regression" },
  { key: "random_forest", name: "Random forest" },
  { key: "gradient_boosting", name: "Gradient boosting" },
] as const;

const SETTING_NAMES: Record<string, string> = {
  alpha: "Penalty", n_estimators: "Trees", min_samples_leaf: "Minimum samples per leaf",
  max_depth: "Maximum depth", learning_rate: "Learning rate",
};

export function TuningComparison({ tuning, loading }: { tuning?: Tuning; loading: boolean }) {
  const scores = TUNING_FAMILIES.flatMap(({ key, name }) => {
    const result = tuning?.[key];
    if (!result || typeof result.best_rmse !== "number" || !Number.isFinite(result.best_rmse)) return [];
    return [{ name, error: result.best_rmse, settings: result.best_params }];
  }).sort((a, b) => a.error - b.error);

  return <section>
    <h2>Model tuning</h2>
    <p className="muted">Which settings fit points per possession best? This search groups rows by season and tries different settings on the filtered play types.</p>
    {scores.length ? <>
      <p className={styles.notice}><strong>{scores.filter(row => row.error === scores[0].error).map(row => row.name).join(" and ")}</strong> recorded the lowest tuning error ({fmt(scores[0].error, 4)} PPP).</p>
      <div className={styles.tableWrap}><table className="table">
        <thead><tr><th scope="col">Model</th><th scope="col">Tuning RMSE (PPP)</th></tr></thead>
        <tbody>{scores.map(row => <tr key={row.name}><th scope="row">{row.name}</th><td>{fmt(row.error, 4)}</td></tr>)}</tbody>
      </table></div>
      <details className={styles.tools}>
        <summary>Settings and inputs tested</summary>
        <dl>{scores.map(row => <React.Fragment key={row.name}><dt><strong>{row.name}</strong></dt><dd>
          {Object.entries(row.settings ?? {}).map(([key, value]) => `${SETTING_NAMES[key] ?? key}: ${value ?? "unlimited"}`).join(" · ") || "Unavailable"}
        </dd></React.Fragment>)}</dl>
        <p>Method: {tuning?.cv?.replace(" (prevents leakage)", "") || "Unavailable"}.</p>
        <p>Inputs: {tuning?.features_used?.map(feature => FEATURE_NAMES[feature] ?? feature).join(", ") || "Unavailable"}.</p>
        <p>Inputs describe the season being measured. The score is the mean RMSE across season groups. A training group can include seasons later than its test group.</p>
      </details>
    </> : !loading && <p>{tuning ? "No tuning scores were returned for these settings." : "Tuning results are unavailable."}</p>}
    <p><Link href="/model-metrics?dataset=synergy">Compare later-season errors in Model Metrics</Link>. That evaluation keeps settings fixed and trains on earlier seasons, so a different model can lead.</p>
  </section>;
}

/** Reuses analysis for the same fold count and possession cutoff so changing views does not require another backend run. */
export default function StatisticalAnalysisPage() {
  const [tab, setTab] = useState<TabKey>("eda");

  // Fixed settings so every reading uses the same sample and split.
  const nSplits = 5;
  const minPoss = 25;
  const [data, setData] = useState<MlAnalysisResponse | null>(null);
  const [cacheTs, setCacheTs] = useState<number | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const reqIdRef = useRef(0);

  const runAnalysis = useCallback(async (refresh = false) => {
    const requestId = ++reqIdRef.current;
    setLoading(true);
    setErr(null);
    try {
      const res = await fetchMlAnalysis({ nSplits, minPoss, refresh });
      if (requestId !== reqIdRef.current) return;
      const ts = Date.now();
      setData(res);
      setCacheTs(ts);
      writeCache({ ts, nSplits, minPoss, data: res });
    } catch (e) {
      if (requestId === reqIdRef.current) {
        setErr(e instanceof Error ? e.message : "Could not load this analysis.");
      }
    } finally {
      if (requestId === reqIdRef.current) setLoading(false);
    }
  }, [nSplits, minPoss]);

  useEffect(() => {
    const cached = readCache(nSplits, minPoss);
    setData(cached?.data ?? null);
    setCacheTs(cached?.ts ?? null);
    setErr(null);
    setLoading(!cached);
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (!cached) {
      timer = setTimeout(() => runAnalysis(), 600);
    }
    return () => {
      clearTimeout(timer);
      reqIdRef.current++;
    };
  }, [nSplits, minPoss, runAnalysis]);

  const topTargetCorr = useMemo(() => {
    const rows = data?.target_feature_corr ?? [];
    return [...rows].sort((a, b) => b.abs - a.abs).slice(0, 10);
  }, [data]);


  // ✅ Safe accessors for Feature Selection tab (fixes dropped/kept/selected possibly missing)
  const corrFilter = data?.feature_selection?.correlation_filter;
  const corrKept = asArray<string>(corrFilter?.kept);
  const corrDropped = asArray<string>(corrFilter?.dropped);
  const kbestSelected = asArray<string>(data?.feature_selection?.select_k_best?.selected);
  const rfeSelected = asArray<string>(data?.feature_selection?.rfe?.selected);

  // Correlation heatmap mode (compact is MUCH lighter to render)
  const heatmapMode = "compact" as "compact" | "full";
  const compactK = 16;

  const heatmap = useMemo(() => {
    const corr = data?.correlations;
    if (!corr?.labels?.length || !corr?.matrix?.length) return null;

    if (heatmapMode === "full") return corr;

    // compact: target + top-K-1 correlated features
    const target = data?.dataset?.target_col;
    const top = (data?.target_feature_corr ?? [])
      .slice()
      .sort((a, b) => b.abs - a.abs)
      .slice(0, Math.max(1, compactK - 1))
      .map((x) => x.feature);

    const keep = new Set<string>();
    if (target) keep.add(target);
    for (const f of top) keep.add(f);

    // preserve original order for readability
    const labels = corr.labels.filter((l) => keep.has(l));
    const idxMap = new Map<string, number>();
    corr.labels.forEach((l, i) => idxMap.set(l, i));
    const idxs = labels.map((l) => idxMap.get(l) ?? -1).filter((i) => i >= 0);

    const matrix = idxs.map((ri) => idxs.map((ci) => corr.matrix?.[ri]?.[ci] ?? NaN));
    return { labels, matrix };
  }, [data, heatmapMode, compactK]);

  return (
    <section className={`card ${styles.workspace}`} style={{ padding: 0, overflow: "hidden" }}>
      <div style={{ padding: "12px 18px", borderBottom: "1px solid #e3e7ef" }}>
        {/* Controls */}
        <div
          style={{
            marginTop: 14,
            display: "flex",
            gap: 10,
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
          }}
        >
          <div className={styles.toolbar}>
            {loading && <span className="muted" role="status">Loading play-type analysis…</span>}
          </div>

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <TabPill active={tab === "eda"} label="Distributions" onClick={() => setTab("eda")} />
            <TabPill active={tab === "correlations"} label="Correlations" onClick={() => setTab("correlations")} />
            <TabPill active={tab === "selection"} label="Feature Selection" onClick={() => setTab("selection")} />
          </div>
        </div>

        {err ? (
          <div
            style={{
              marginTop: 12,
              padding: 12,
              borderRadius: 14,
              border: "1px solid rgba(239,68,68,0.22)",
              background: "rgba(239,68,68,0.06)",
              color: "rgba(153,27,27,0.95)",
              fontSize: 13,
              fontWeight: 800,
            }}
          >
            <p role="alert">{err}</p>
            <button type="button" className="btn btn--secondary" disabled={loading} onClick={() => runAnalysis()}>Try again</button>
          </div>
        ) : null}
      </div>

      {/* BODY */}
      <div style={{ padding: 18 }}>
        {/* If no data and not loading: callout */}
        {!data && !loading && !err ? (
          <div
            style={{
              padding: 14,
              borderRadius: 16,
              border: "1px solid rgba(15,23,42,0.10)",
              background: "rgba(255,255,255,0.75)",
              boxShadow: "0 18px 30px rgba(15,23,42,0.05)",
            }}
          >
            <div style={{ fontWeight: 900, marginBottom: 6 }}>No results loaded for these settings.</div>
            <div className="muted" style={{ fontSize: 13 }}>
              Try again in a moment.
            </div>
          </div>
        ) : null}

        {/* EDA */}
        {tab === "eda" ? (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "baseline",
                justifyContent: "space-between",
                gap: 12,
                flexWrap: "wrap",
              }}
            >
              <div>
                <h2 style={{ margin: "2px 0 6px", fontSize: 18, fontWeight: 900 }}>Distributions</h2>
                <p className="muted" style={{ fontSize: 13, margin: 0 }}>
                  How possessions and PPP are spread across team play types with at least {fmtInt(data?.dataset?.min_poss_filter ?? minPoss)} possessions.
                </p>
              </div>
            </div>

            {data?.eda ? (
              <div className="grid" style={{ marginTop: 12, gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 320px), 1fr))" }}>
                <Histogram title="Possessions per team play type" xLabel="Possessions in the season" hist={data.eda.hist_poss} digits={0} />
                <Histogram title="Points per possession (PPP)" xLabel="PPP" hist={data.eda.hist_ppp} digits={2} />
              </div>
            ) : (
              <p className="muted" style={{ marginTop: 12 }}>
                No EDA loaded.
              </p>
            )}
          </>
        ) : null}

        {/* CORRELATIONS */}
        {tab === "correlations" ? (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "baseline",
                justifyContent: "space-between",
                gap: 12,
                flexWrap: "wrap",
              }}
            >
              <div>
                <h2 style={{ margin: "2px 0 6px", fontSize: 18, fontWeight: 900 }}>Correlations</h2>
                <p className="muted" style={{ fontSize: 13, margin: 0 }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}><span aria-hidden="true" style={dot("rgb(59,130,246)")} />Positive</span>{" "}
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 6, marginLeft: 14 }}><span aria-hidden="true" style={dot("rgb(239,68,68)")} />Negative</span>
                </p>
              </div>
            </div>

            {topTargetCorr.length ? (
              <div style={{ marginTop: 12 }}>
                <h3 style={{ margin: "8px 0 6px", fontSize: 16, fontWeight: 900 }}>Top correlations with target</h3>
                <div style={{ display: "grid", gap: 8, marginTop: 10 }}>
                  {topTargetCorr.map((r) => {
                    const w = clamp01(r.abs) * 100;
                    return (
                      <div
                        key={r.feature}
                        style={{
                          display: "grid",
                          gridTemplateColumns: "minmax(0, 1.2fr) minmax(40px, 2fr) minmax(50px, .6fr)",
                          gap: 10,
                          alignItems: "center",
                        }}
                      >
                        <div style={{ fontSize: 13, fontFamily: "var(--mono)" }}>{r.feature}</div>

                        <div
                          style={{
                            height: 12,
                            borderRadius: 999,
                            background: "rgba(15,23,42,0.08)",
                            overflow: "hidden",
                            boxShadow: "inset 0 1px 2px rgba(15,23,42,0.08)",
                          }}
                          title={`corr = ${fmt(r.corr, 3)} | abs = ${fmt(r.abs, 3)}`}
                        >
                          <div
                            style={{
                              width: `${w}%`,
                              height: "100%",
                              background:
                                r.corr >= 0
                                  ? "linear-gradient(90deg, rgba(59,130,246,0.70), rgba(59,130,246,0.35))"
                                  : "linear-gradient(90deg, rgba(239,68,68,0.70), rgba(239,68,68,0.35))",
                            }}
                          />
                        </div>

                        <div style={{ textAlign: "right", fontFamily: "var(--mono)", fontSize: 12 }}>
                          {fmt(r.corr, 3)}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : null}

            {heatmap ? (
              <div style={{ marginTop: 16 }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    gap: 12,
                    flexWrap: "wrap",
                    alignItems: "center",
                  }}
                >
                  <div>
                    <h3 style={{ margin: "8px 0 6px", fontSize: 16, fontWeight: 900 }}>
                      Correlation heatmap
                    </h3>
                  </div>
                </div>

                <div style={{ overflowX: "auto", marginTop: 10 }}>
                  <table className="table">
                    <thead>
                      <tr>
                        <th
                          style={{
                            position: "sticky",
                            left: 0,
                            background: "rgba(15,23,42,0.03)",
                          }}
                        >
                          {" "}
                        </th>
                        {heatmap.labels.map((c) => (
                          <th key={c} style={{ fontFamily: "var(--mono)" }}>
                            {c}
                          </th>
                        ))}
                      </tr>
                    </thead>

                    <tbody>
                      {heatmap.labels.map((rLabel, i) => (
                        <tr key={rLabel}>
                          <td
                            style={{
                              position: "sticky",
                              left: 0,
                              background: "rgba(255,255,255,0.92)",
                              fontFamily: "var(--mono)",
                            }}
                          >
                            {rLabel}
                          </td>

                          {(heatmap.matrix[i] ?? []).map((v, j) => (
                            <td
                              key={`${i}-${j}`}
                              style={{
                                background: corrBg(v),
                                fontFamily: "var(--mono)",
                                textAlign: "right",
                              }}
                              title={`corr(${rLabel}, ${heatmap.labels[j]}) = ${fmt(v, 3)}`}
                            >
                              {fmt(v, 2)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <p className="muted" style={{ marginTop: 12 }}>
                No correlation matrix loaded.
              </p>
            )}
          </>
        ) : null}

        {/* FEATURE SELECTION */}
        {tab === "selection" ? (
          <>
            <div
              style={{
                display: "flex",
                alignItems: "baseline",
                justifyContent: "space-between",
                gap: 12,
                flexWrap: "wrap",
              }}
            >
              <div>
                <h2 style={{ margin: "2px 0 6px", fontSize: 18, fontWeight: 900 }}>Feature Selection</h2>
              </div>
            </div>

            {data?.feature_selection ? (
              <div className="grid" style={{ marginTop: 12 }}>
                <div className="kpi">
                  <div className="label">
                    <h3 style={{ margin: 0, fontSize: 18, fontWeight: 900, color: "rgba(15,23,42,0.9)" }}>Correlation filter</h3>
                  </div>
                  <div className="muted" style={{ fontSize: 13, marginTop: 8 }}>
                    Threshold: <strong>{fmt(corrFilter?.threshold, 2)}</strong>
                  </div>

                  <div style={{ marginTop: 10, display: "flex", gap: 8, flexWrap: "wrap" }}>
                    <span
                      className="badge blue"
                      style={{ background: "rgba(59,130,246,0.12)", color: "rgba(30,64,175,0.95)" }}
                    >
                      Kept: {corrKept.length}
                    </span>
                    <span className="badge" style={{ background: "rgba(15,23,42,0.06)" }}>
                      Dropped: {corrDropped.length}
                    </span>
                  </div>


                  <div style={{ marginTop: 10 }}>
                    <div style={{ marginTop: 10, display: "grid", gap: 10 }}>
                      <div>
                        <div style={{ fontWeight: 900, fontSize: 13, marginBottom: 6 }}>Kept</div>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {corrKept.map((f) => (
                            <span
                              key={f}
                              className="badge blue"
                              style={{ background: "rgba(59,130,246,0.12)", color: "rgba(30,64,175,0.95)" }}
                            >
                              {f}
                            </span>
                          ))}
                        </div>
                      </div>

                      <div>
                        <div style={{ fontWeight: 900, fontSize: 13, marginBottom: 6 }}>Dropped</div>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {corrDropped.map((f) => (
                            <span key={f} className="badge" style={{ background: "rgba(15,23,42,0.06)" }}>
                              {f}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="kpi">
                  <div className="label">
                    <h3 style={{ margin: 0, fontSize: 18, fontWeight: 900, color: "rgba(15,23,42,0.9)" }}>SelectKBest (f_regression)</h3>
                  </div>
                  <div className="muted" style={{ fontSize: 13, marginTop: 8 }}>
                    k = <strong>{data.feature_selection.select_k_best.k}</strong>
                  </div>

                  <div style={{ marginTop: 10, display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {kbestSelected.map((f) => (
                      <span
                        key={f}
                        className="badge blue"
                        style={{ background: "rgba(59,130,246,0.12)", color: "rgba(30,64,175,0.95)" }}
                      >
                        {f}
                      </span>
                    ))}
                  </div>

                </div>

                <div className="kpi">
                  <div className="label">
                    <h3 style={{ margin: 0, fontSize: 18, fontWeight: 900, color: "rgba(15,23,42,0.9)" }}>RFE (Ridge wrapper)</h3>
                  </div>

                  <div style={{ marginTop: 10, display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {rfeSelected.map((f) => (
                      <span
                        key={f}
                        className="badge"
                        style={{ background: "rgba(16,185,129,0.12)", color: "rgba(5,150,105,0.95)" }}
                      >
                        {f}
                      </span>
                    ))}
                  </div>

                </div>
              </div>
            ) : (
              <p className="muted" style={{ marginTop: 12 }}>
                No feature selection results loaded.
              </p>
            )}
          </>
        ) : null}


      </div>
    </section>
  );
}
