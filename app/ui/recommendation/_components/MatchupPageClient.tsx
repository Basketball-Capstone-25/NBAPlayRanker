// Baseline matchup rankings, season evidence and downloads.

"use client";

import Link from "next/link";
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  API_BASE,
  authenticatedDownload,
  baselineRank,
  fetchBaselineInfo,
  fetchMetaOptions,
  fetchPlaytypeViz,
  recommendationSeasonsOf,
  type RankBy,
} from "../../../services/recommendation";
import { baselineNumber, formatBaselineNumber as fmt } from "../../../domain/baseline-metrics";
import { normalizeWeights } from "../../../domain/weight-calculation";
import { useAccountTeam } from "../../_shared/useAccountTeam";
import ReportExport from "../../_shared/components/ReportExport";
import TopPickCall from "../../_shared/components/TopPickCall";
import TopPickBadge from "../../_shared/components/TopPickBadge";
import SeasonMultiSelect from "../../_shared/components/SeasonMultiSelect";
import { linkedSeasons, parseSeasonSelection, seasonSelectionLabel } from "../../../domain/season-selection";
import SeasonSummary from "../../_shared/components/SeasonSummary";
import { topPickIndexes } from "../../../domain/top-pick";
import { baselineReport, resultKey } from "../../../infrastructure/report-export";

type MetaOptions = {
  seasons: string[];
  teams: string[];
  teamNames?: Record<string, string>;
  playTypes?: string[];
  sides?: string[];
  hasMlPredictions?: boolean;
  _fallback?: boolean;
};

type BaselineInfo = {
  formula?: string;
  defaults?: { w_off?: number; w_def?: number };
  definitions?: Record<string, string>;
  whyShrinkage?: string;
};

type BaselineRow = Awaited<ReturnType<typeof baselineRank>>[number];

function courtMapNotice(row: BaselineRow | undefined): string | null {
  if (!row || row.courtMapAvailable === true) return null;
  if (row.courtMapAvailable === false) return `No court zone is mapped for ${row.playType}.`;
  return `Court map availability has not been confirmed for ${row.playType}.`;
}

type VizResponse = {
  caption: string;
  image_base64: string;
};

// Signed edge, e.g. +0.048 or -0.010; missing values stay distinct from zero.
function fmtEdge(value: unknown, digits = 3) {
  const x = baselineNumber(value);
  return x === null ? "Unavailable" : `${x >= 0 ? "+" : ""}${x.toFixed(digits)}`;
}
function clamp01(x: number) {
  return Math.max(0, Math.min(1, x));
}
function safePct(value: unknown) {
  const rate = baselineNumber(value);
  return rate === null ? "Unavailable" : `${(rate * 100).toFixed(1)}%`;
}

// SCRUM-824: no matchup is pre-selected. A link may carry one (for example
// "Compare Baseline" on Context ML); only values that exist in the data are used.
function linkedMatchup(search: string, seasons: string[], teams: string[]) {
  const params = new URLSearchParams(search);
  const pick = (key: string, allowed: string[]) => {
    const value = params.get(key) ?? "";
    return allowed.includes(value) ? value : "";
  };
  return { season: linkedSeasons(params.get("season"), seasons), our: pick("our", teams), opp: pick("opp", teams) };
}

function Icon({ name }: { name: "play" | "download" | "map" | "pdf" | "info" }) {
  const common = {
    width: 16,
    height: 16,
    viewBox: "0 0 24 24",
    fill: "none",
    xmlns: "http://www.w3.org/2000/svg",
  };
  switch (name) {
    case "play":
      return (
        <svg {...common}>
          <path d="M10 8.5v7l6-3.5-6-3.5Z" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
          <path d="M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Z" stroke="currentColor" strokeWidth="2" />
        </svg>
      );
    case "download":
      return (
        <svg {...common}>
          <path d="M12 3v10" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          <path d="M8 10l4 4 4-4" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
          <path d="M5 21h14" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
      );
    case "map":
      return (
        <svg {...common}>
          <path
            d="M9 18l-6 3V6l6-3 6 3 6-3v15l-6 3-6-3Z"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinejoin="round"
          />
          <path d="M9 3v15" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          <path d="M15 6v15" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
      );
    case "pdf":
      return (
        <svg {...common}>
          <path d="M7 3h7l3 3v15H7V3Z" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
          <path d="M14 3v4h4" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
          <path d="M9 14h6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          <path d="M9 17h6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
      );
    default:
      return (
        <svg {...common}>
          <path d="M12 22a10 10 0 1 0 0-20 10 10 0 0 0 0 20Z" stroke="currentColor" strokeWidth="2" />
          <path d="M12 10v7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          <path d="M12 7h.01" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
      );
  }
}

/** Show the empty message only after the selected matchup has finished loading. */
export function BaselineEmptyState({ completed, hasRows, className }: { completed: boolean; hasRows: boolean; className?: string }) {
  return <p className={className} role="status">{completed ? "No play-type data is available for this matchup and season. Try another season or team." : hasRows ? "Inputs changed. Run Baseline again to update the rankings." : "Pick teams and a season, then click Run Baseline."}</p>;
}

/** Rank plays with the selected weights. The completed request key ties the season summary and export to the same matchup. */
export default function MatchupPage() {
  // Meta drives dropdowns (seasons/teams)
  const [meta, setMeta] = useState<MetaOptions>({
    seasons: [],
    teams: [],
    teamNames: {},
    playTypes: [],
    sides: ["offense", "defense"],
    hasMlPredictions: false,
  });

  // Extra notes shown in the details section.
  const [baselineInfo, setBaselineInfo] = useState<BaselineInfo | null>(null);

  // Inputs
  const [season, setSeason] = useState("");
  const [our, setOur] = useState("");
  const [opp, setOpp] = useState("");
  const [k, setK] = useState(5);
  // SCRUM-978: predicted PPP is the default order; edge is an option.
  const [rankBy, setRankBy] = useState<RankBy>("ppp");

  // Weights
  const [wOff, setWOff] = useState(0.5);
  const [wDef, setWDef] = useState(0.5);

  // Results
  const [rows, setRows] = useState<BaselineRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loadedKey, setLoadedKey] = useState("");

  // Optional: show extra math fields in the details section.
  const [showMath, setShowMath] = useState(false);

  // Viz state
  const [vizPlayType, setVizPlayType] = useState<string>("");
  const [viz, setViz] = useState<VizResponse | null>(null);
  const [vizLoading, setVizLoading] = useState(false);
  const [vizError, setVizError] = useState<string | null>(null);
  const [loadedVizKey, setLoadedVizKey] = useState("");
  const baselineRequestId = useRef(0);
  const vizRequestId = useRef(0);

  // Init meta + model settings (no matchup is pre-selected, SCRUM-824)
  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        setError(null);

        const m = await fetchMetaOptions();
        if (cancelled) return;
        setMeta(m);

        const linked = linkedMatchup(window.location.search, recommendationSeasonsOf(m), m.teams ?? []);
        setSeason((prev) => prev || linked.season);
        setOur((prev) => prev || linked.our);
        setOpp((prev) => prev || linked.opp);

        const b = await fetchBaselineInfo();
        if (cancelled) return;
        setBaselineInfo(b);

        if (b?.defaults?.w_off != null) setWOff(Number(b.defaults.w_off));
        if (b?.defaults?.w_def != null) setWDef(Number(b.defaults.w_def));
      } catch (e: any) {
        console.error(e);
        if (!cancelled) setError(e?.message ?? "Failed to load metadata.");
      }
    }

    init();
    return () => {
      cancelled = true;
    };
  }, []);

  // SCRUM-842: the account team is the only input pre-filled, and only when blank.
  const accountTeam = useAccountTeam(meta?.teams);
  useEffect(() => {
    if (accountTeam) setOur((prev) => prev || accountTeam);
  }, [accountTeam]);

  const metaReady = useMemo(
    () => recommendationSeasonsOf(meta).length > 0 && (meta?.teams?.length ?? 0) > 0,
    [meta]
  );

  const norm = useMemo(() => normalizeWeights(wOff, wDef), [wOff, wDef]);

  const canRun = useMemo(() => {
    if (!metaReady) return false;
    if (!season || !our || !opp) return false;
    if (our === opp) return false;
    return true;
  }, [metaReady, season, our, opp]);

  const exportFilters = { season, our, opp, k, w_off: norm.wOff, w_def: norm.wDef, rank_by: rankBy };
  const currentKey = resultKey(exportFilters);
  const currentKeyRef = useRef(currentKey);
  currentKeyRef.current = currentKey;
  const currentVizKey = `${currentKey}|${vizPlayType}`;
  const currentVizKeyRef = useRef(currentVizKey);
  currentVizKeyRef.current = currentVizKey;
  const currentViz = loadedVizKey === currentVizKey ? viz : null;
  const resultsCurrent = loadedKey === currentKey && rows.length > 0 && !loading && !error;
  const summaryReady = loadedKey === currentKey && !loading && !error;
  const exportPayload = resultsCurrent ? baselineReport(exportFilters, rows) : null;

  const runContextHref = useMemo(() => {
    const qs = new URLSearchParams({ season, our, opp, k: String(k) });
    return `/context?${qs.toString()}`;
  }, [season, our, opp, k]);

  const matchupLabel = useMemo(() => {
    const ourName = meta.teamNames?.[our];
    const oppName = meta.teamNames?.[opp];
    const left = ourName ? `${our} (${ourName})` : our;
    const right = oppName ? `${opp} (${oppName})` : opp;
    return `${left} vs ${right}`;
  }, [meta.teamNames, our, opp]);

  // Reset viz when matchup changes
  useEffect(() => {
    baselineRequestId.current++;
    vizRequestId.current++;
    setLoading(false);
    setVizLoading(false);
    setError(null);
    setViz(null);
    setLoadedVizKey("");
    setVizError(null);
    setVizPlayType("");
  }, [currentKey]);

  useEffect(() => () => { baselineRequestId.current++; vizRequestId.current++; }, []);

  function getPdfUrlForPlayType(playType: string) {
    if (!season || !our || !opp || !playType) return "#";
    const params = new URLSearchParams({
      season,
      our,
      opp,
      play_type: playType,
      k: String(k),
      w_off: String(norm.wOff),
    });
    return `${API_BASE}/export/playtype-viz.pdf?${params.toString()}`;
  }

  async function runBaseline() {
    if (!season || !our || !opp) {
      setError("Please select a season, our team, and an opponent.");
      return;
    }
    if (our === opp) {
      setError("Our team and opponent must be different.");
      return;
    }

    const requestId = ++baselineRequestId.current;
    const requestKey = currentKey;
    vizRequestId.current++;
    setViz(null);
    setLoadedVizKey("");
    setVizLoading(false);
    setVizError(null);
    try {
      setLoading(true);
      setError(null);
      setRows([]);
      setLoadedKey("");

      const out = await baselineRank({
        season,
        our,
        opp,
        k,
        wOff: norm.wOff,
        wDef: norm.wDef,
        rankBy,
      });

      if (requestId === baselineRequestId.current && requestKey === currentKeyRef.current) {
        setRows(Array.isArray(out) ? out : []);
        setLoadedKey(requestKey);
      }
    } catch (e: any) {
      if (requestId === baselineRequestId.current && requestKey === currentKeyRef.current) {
        setError(e?.message ?? "Failed to generate baseline recommendations.");
        setRows([]);
      }
    } finally {
      if (requestId === baselineRequestId.current) setLoading(false);
    }
  }

  async function runViz(playTypeOverride?: string) {
    const pt = (playTypeOverride ?? vizPlayType)?.trim();
    if (!pt) {
      setVizError("Pick a play type first.");
      return;
    }
    if (!season || !our || !opp) {
      setVizError("Select season/teams first.");
      return;
    }

    if (!resultsCurrent || !rows.some(row => row.playType === pt && row.courtMapAvailable === true)) return;
    const requestId = ++vizRequestId.current;
    const requestKey = `${currentKey}|${pt}`;
    try {
      setVizLoading(true);
      setVizError(null);
      setViz(null);
      setLoadedVizKey("");

      const out = await fetchPlaytypeViz({
        season,
        our,
        opp,
        playType: pt,
        wOff: norm.wOff,
      });

      if (requestId === vizRequestId.current && requestKey === currentVizKeyRef.current) {
        setViz(out);
        setLoadedVizKey(requestKey);
      }
    } catch (e: any) {
      if (requestId === vizRequestId.current && requestKey === currentVizKeyRef.current) {
        setVizError(e?.message ?? "Failed to generate court visualization.");
        setViz(null);
      }
    } finally {
      if (requestId === vizRequestId.current) setVizLoading(false);
    }
  }

  const bestRow = rows[0]?.pppPred != null ? rows[0] : null;
  // SCRUM-496: the #1 play and any play tied with it on the displayed score.
  // SCRUM-978: ties are checked on the value the rows are ranked by.
  const topPicks = useMemo(
    () => new Set(bestRow ? topPickIndexes(rows.map((r) => (rankBy === "edge" ? r.edge : r.pppPred))) : []),
    [bestRow, rows, rankBy]
  );
  const topTied = topPicks.size > 1;


  // Default viz play type to #1
  useEffect(() => {
    if (!rows.length) return;
    if (vizPlayType) return;
    if (bestRow?.playType) setVizPlayType(bestRow.playType);
  }, [rows, bestRow, vizPlayType]);

  const selectedMapRow = rows.find(row => row.playType === vizPlayType);
  const mapNotice = courtMapNotice(selectedMapRow);
  const bestMapNotice = courtMapNotice(bestRow ?? undefined);
  const vizReady = resultsCurrent && selectedMapRow?.courtMapAvailable === true;

  return (
    <section className="pageRoot">
      <style jsx>{`
        .pageRoot {
          max-width: 1200px;
          margin: 0 auto;
          padding: 28px 20px 48px;
          color: #17243d;
        }

        .hero {
          display: grid;
          gap: 10px;
          margin-bottom: 22px;
        }

        .heroTop {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          flex-wrap: wrap;
        }

        .badge {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 6px 10px;
          border-radius: 999px;
          border: 1px solid rgba(15, 23, 42, 0.1);
          background: rgba(15, 23, 42, 0.03);
          color: rgba(15, 23, 42, 0.75);
          font-size: 12px;
          white-space: nowrap;
        }

        h1 {
          margin: 0;
          font-size: clamp(26px, 3vw, 34px);
          letter-spacing: -0.035em;
          line-height: 1.15;
        }

        .sub {
          margin: 0;
          color: rgba(15, 23, 42, 0.7);
          font-size: 13px;
          line-height: 1.45;
        }

        .card {
          border-radius: 18px;
          border: 1px solid #e3e7ef;
          background: #fff;
          padding: 22px;
          box-shadow: 0 4px 18px rgba(23, 36, 61, 0.025);
        }

        .grid2 {
          display: grid;
          grid-template-columns: 1fr;
          gap: 12px;
        }
        @media (min-width: 860px) {
          .grid2 {
            grid-template-columns: 1.05fr 0.95fr;
            align-items: start;
          }
        }

        .sectionTitle {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          flex-wrap: wrap;
          margin-bottom: 10px;
        }
        .sectionTitle h2 {
          margin: 0;
          font-size: 17px;
          letter-spacing: -0.02em;
        }

        .inputs {
          display: grid;
          grid-template-columns: 1fr;
          gap: 10px;
        }
        @media (min-width: 640px) {
          .inputs {
            grid-template-columns: repeat(4, minmax(0, 1fr));
          }
        }

        label {
          display: grid;
          gap: 6px;
          font-size: 12px;
          color: rgba(15, 23, 42, 0.8);
        }

        .input {
          width: 100%;
          border-radius: 12px;
          border: 1px solid rgba(15, 23, 42, 0.12);
          background: rgba(255, 255, 255, 0.95);
          padding: 10px 10px;
          font-size: 13px;
          color: rgba(15, 23, 42, 0.92);
          outline: none;
        }

        .row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          flex-wrap: wrap;
          margin-top: 12px;
          padding-top: 12px;
          border-top: 1px solid rgba(15, 23, 42, 0.08);
        }

        .btn {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 10px 12px;
          border-radius: 10px;
          border: 1px solid #d8deea;
          background: rgba(255, 255, 255, 0.9);
          color: rgba(15, 23, 42, 0.92);
          font-weight: 650;
          font-size: 13px;
          text-decoration: none;
          cursor: pointer;
        }

        .btnPrimary {
          border: 1px solid #6950d4;
          background: #6950d4;
          color: #fff;
          box-shadow: 0 3px 8px rgba(105, 80, 212, 0.14);
        }

        .btn:disabled {
          opacity: 0.55;
          cursor: not-allowed;
        }

        .muted {
          color: rgba(15, 23, 42, 0.68);
          font-size: 12px;
          margin: 0;
        }

        .error {
          margin-top: 10px;
          font-size: 12px;
          color: rgba(185, 28, 28, 0.92);
        }

        .weightBox {
          border: 1px solid rgba(15, 23, 42, 0.1);
          background: rgba(15, 23, 42, 0.02);
          border-radius: 14px;
          padding: 10px;
          display: grid;
          gap: 8px;
        }

        .weightTop {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          flex-wrap: wrap;
        }

        .range {
          width: 100%;
        }

        .resultsCard {
          margin-top: 20px;
        }

        .topRec {
          border: 1px solid rgba(15, 23, 42, 0.1);
          border-radius: 14px;
          padding: 12px;
          background: rgba(255, 255, 255, 0.9);
        }

        .topRecTitle {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 10px;
          flex-wrap: wrap;
        }

        .playName {
          font-weight: 900;
          font-size: 15px;
          letter-spacing: -0.2px;
        }

        .barList {
          display: grid;
          gap: 10px;
          margin-top: 12px;
        }

        .barRow {
          display: grid;
          grid-template-columns: 1fr;
          gap: 8px;
        }

        @media (min-width: 720px) {
          .barRow {
            grid-template-columns: 240px 1fr 80px;
            align-items: center;
            gap: 10px;
          }
        }

        .barLabel {
          display: grid;
          gap: 2px;
        }

        .meter {
          height: 10px;
          border-radius: 999px;
          background: rgba(15, 23, 42, 0.1);
          overflow: hidden;
        }

        .meter > div {
          height: 100%;
          background: #7964cf;
        }

        .mono {
          font-family: var(--mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace);
          font-size: 12px;
        }

        details.moreInfo {
          margin-top: 14px;
          border-top: 1px solid rgba(15, 23, 42, 0.08);
          padding-top: 12px;
        }
        details.moreInfo summary {
          cursor: pointer;
          font-weight: 900;
          color: rgba(15, 23, 42, 0.9);
          list-style: disclosure-closed;
        }


        .tableWrap {
          overflow-x: auto;
          border-radius: 14px;
          border: 1px solid rgba(15, 23, 42, 0.1);
          background: rgba(255, 255, 255, 0.86);
          margin-top: 10px;
        }

        table {
          width: max-content;
          min-width: 100%;
          border-collapse: collapse;
        }

        th,
        td {
          padding: 10px 10px;
          border-bottom: 1px solid rgba(15, 23, 42, 0.08);
          text-align: left;
          font-size: 12px;
          white-space: nowrap;
        }

        th {
          font-weight: 900;
          color: rgba(15, 23, 42, 0.82);
          background: rgba(15, 23, 42, 0.02);
        }

        .imgFrame {
          width: 100%;
          overflow: hidden;
          border-radius: 14px;
          border: 1px solid rgba(15, 23, 42, 0.12);
          background: rgba(15, 23, 42, 0.02);
          margin-top: 10px;
        }
        .imgFrame img {
          width: 100%;
          height: auto;
          display: block;
        }
        .advanced {
          margin-top: 18px;
          border-top: 1px solid #e9ecf2;
          padding-top: 14px;
        }
        .advanced > summary {
          cursor: pointer;
          font-size: 13px;
          font-weight: 650;
          color: #55439f;
          padding: 4px 0;
        }
        .advanced[open] > summary { margin-bottom: 14px; }
        .input:focus-visible, .btn:focus-visible, .chipBtn:focus-visible,
        .range:focus-visible, summary:focus-visible {
          outline: 3px solid #b8a9ef;
          outline-offset: 3px;
        }
        .btn:not(:disabled):hover { border-color: #a99ad9; background: #f7f5fd; }
        .btnPrimary:not(:disabled):hover { background: #5940bd; color: #fff; }
        .range { accent-color: #6950d4; }
        .emptyState {
          margin: 0;
          padding: 28px 18px;
          border-radius: 12px;
          background: #f7f8fc;
          color: #59677c;
          text-align: center;
          font-size: 14px;
          line-height: 1.6;
        }
        @media (max-width: 639px) {
          .pageRoot { padding: 20px 12px 36px; }
          .card { padding: 16px; }
          .badge { white-space: normal; }
          .heroTop { align-items: flex-start; }
        }
      `}</style>

      {/* Header */}
      <div className="hero">
        <div className="heroTop">
          <div className="badge">
            <Icon name="info" /> Matchup planning
          </div>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <Link className="btn" href="/matchup-dashboard">
              Matchup dashboard
            </Link>
            <Link className="btn" href={runContextHref}>
              Add game context
            </Link>
          </div>
        </div>

        <h1>Find your best plays</h1>
        <p className="sub">
          Rank your offense against their defense. Season-based estimates, not a next-game forecast.
        </p>
      </div>

      {/* Inputs + Run */}
      <div className="card">
        <div className="sectionTitle">
          <h2>Choose your matchup</h2>
          <span className="badge">{metaReady ? "Ready" : meta?._fallback ? "Data unavailable" : "Loading…"}</span>
        </div>

        <div className="inputs">
          <SeasonMultiSelect seasons={recommendationSeasonsOf(meta)} value={season} onChange={setSeason} />

          <label>
            Plays to show <span className="muted" style={{ fontWeight: 400 }}>(model setting)</span>
            <select className="input" value={k} onChange={(e) => setK(Number(e.target.value))}>
              {[3, 5, 7, 10].map((x) => (
                <option key={x} value={x}>
                  {x}
                </option>
              ))}
            </select>
          </label>

          <label>
            Rank by
            <select className="input" value={rankBy} onChange={(e) => setRankBy(e.target.value as RankBy)}>
              <option value="ppp">Predicted PPP</option>
              <option value="edge">Matchup edge (vs league average)</option>
            </select>
          </label>

          <label>
            Our Team
            <select className="input" value={our} onChange={(e) => setOur(e.target.value)}>
              <option value="" disabled>Choose our team</option>
              {(meta.teams ?? []).map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>

          <label>
            Opponent
            <select className="input" value={opp} onChange={(e) => setOpp(e.target.value)}>
              <option value="" disabled>Choose an opponent</option>
              {(meta.teams ?? []).map((t) => (
                <option key={t} value={t} disabled={t === our}>
                  {t}
                </option>
              ))}
            </select>
          </label>
        </div>

        <details className="advanced">
          <summary>Adjust ranking weights · {Math.round(norm.wOff * 100)}% offense / {Math.round(norm.wDef * 100)}% defense</summary>
          <div className="grid2">
            <div className="weightBox">
              <div className="weightTop">
                <div>
                  <div style={{ fontWeight: 900, fontSize: 12 }}>Offense weight</div>
                  <p className="muted">Controls how much our offense drives the ranking.</p>
                </div>
                <input
                  className="input"
                  style={{ width: 90 }}
                  type="number"
                  aria-label="Offense weight"
                  step="0.05"
                  min={0}
                  max={1}
                  value={wOff}
                  onChange={(e) => setWOff(Number(e.target.value))}
                />
              </div>
              <input
                className="range"
                type="range"
                aria-label="Offense weight slider"
                min={0}
                max={1}
                step={0.01}
                value={Number.isFinite(wOff) ? wOff : 0}
                onChange={(e) => setWOff(Number(e.target.value))}
              />
            </div>

            <div className="weightBox">
              <div className="weightTop">
                <div>
                  <div style={{ fontWeight: 900, fontSize: 12 }}>Defense weight</div>
                  <p className="muted">Controls how much opponent defense drives the ranking.</p>
                </div>
                <input
                  className="input"
                  style={{ width: 90 }}
                  type="number"
                  aria-label="Defense weight"
                  step="0.05"
                  min={0}
                  max={1}
                  value={wDef}
                  onChange={(e) => setWDef(Number(e.target.value))}
                />
              </div>
              <input
                className="range"
                type="range"
                aria-label="Defense weight slider"
                min={0}
                max={1}
                step={0.01}
                value={Number.isFinite(wDef) ? wDef : 0}
                onChange={(e) => setWDef(Number(e.target.value))}
              />
            </div>
          </div>

        </details>

        <div className="row">
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <button className="btn btnPrimary" type="button" onClick={runBaseline} disabled={!canRun || loading}>
              <Icon name="play" /> {loading ? "Running…" : "Run Baseline"}
            </button>

            <ReportExport payload={exportPayload}
              disabledReason={loading ? "Wait for the rankings to finish." : !resultsCurrent && rows.length ? "Inputs changed. Run Baseline again before exporting." : undefined}
              description="Export the displayed rankings and matchup settings." />
          </div>

          <div className="badge">{season && our && opp ? matchupLabel : "Select teams"}</div>
        </div>

        {error ? <div className="error" role="alert">{error}</div> : null}
      </div>

      <SeasonSummary filters={summaryReady && parseSeasonSelection(season).length === 1 ? { season, our, opp, k, w_off: norm.wOff } : null}
        unavailableReason={parseSeasonSelection(season).length > 1
          ? "The season summary compares with one recorded season. Pick a single season to see it."
          : "Run Baseline to see the summary for these rankings."} />

      {/* Results */}
      <div className="card resultsCard">
        <div className="sectionTitle">
          <h2>Top recommendations</h2>
          <span className="badge">{resultsCurrent ? `${our} vs ${opp} • ${seasonSelectionLabel(season)} regular season` : "Run to see results"}</span>
        </div>
        <p className="muted" style={{ marginTop: 0 }}>
          {rankBy === "edge"
            ? "Ranked by edge: how much higher the predicted points per possession is than the league average for that play type."
            : "Ranked by predicted points per possession. The league average and edge beside each play show how much of it comes from this matchup."}
        </p>

        {!loading && !resultsCurrent ? (
          <BaselineEmptyState className="emptyState" completed={summaryReady} hasRows={rows.length > 0} />
        ) : loading ? (
          <p className="emptyState" role="status">Finding the strongest plays for this matchup…</p>
        ) : (
          <>
            {/* Top 1 */}
            {bestRow ? (
              <div className="topRec">
                <div className="topRecTitle">
                  <div className="playName">
                    #1 {bestRow.playType}
                    <div><TopPickCall rows={rows} current={resultsCurrent} /></div>
                    {topTied ? (
                      <div className="muted" style={{ fontSize: 12 }} data-testid="top-pick-tie">
                        <TopPickBadge tied /> Tied with {[...topPicks].slice(1).map((i) => rows[i].playType).join(", ")} on {rankBy === "edge" ? "edge" : "predicted PPP"}
                      </div>
                    ) : null}
                  </div>
                  <div className="badge">
                    Estimated points / possession <span className="mono">{fmt(bestRow.pppPred, 3)}</span>
                    {" "}= league avg <span className="mono">{fmt(bestRow.leagueRef, 3)}</span>
                    {" "}<span className="mono">{fmtEdge(bestRow.edge, 3)}</span> edge
                  </div>
                </div>
                <p className="muted" style={{ marginTop: 8 }}>
                  {bestRow.rationale}
                </p>

                {bestMapNotice ? (
                  <p className="muted">{bestMapNotice}</p>
                ) : (
                  <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 10 }}>
                    <button
                      className="btn"
                      type="button"
                      onClick={() => {
                        setVizPlayType(bestRow.playType);
                        runViz(bestRow.playType);
                      }}
                      disabled={!resultsCurrent || vizLoading}
                    >
                      <Icon name="map" /> {vizLoading ? "Generating…" : "Generate map"}
                    </button>

                    <button className="btn" type="button" disabled={!resultsCurrent} onClick={() => authenticatedDownload(getPdfUrlForPlayType(bestRow.playType)).catch(e => setError(String(e)))}>
                      <Icon name="pdf" /> Download court diagram
                    </button>
                  </div>
                )}
              </div>
            ) : null}

            {/* Top-K bars */}
            <div className="barList" style={{ marginTop: 12 }}>
              {rows.map((r, idx) => {
                // Stable bar scale (avoid “blowing up” on high PPP)
                const width = r.pppPred === null ? null : clamp01(r.pppPred / 1.4) * 100;
                return (
                  <div key={`${r.playType}-${idx}`} className={topPicks.has(idx) ? "barRow topPickRow" : "barRow"}>
                    <div className="barLabel">
                      <div style={{ fontWeight: 900, fontSize: 12 }}>
                        {r.pppPred === null ? "Unranked" : `#${idx + 1}`} {r.playType}
                        {topPicks.has(idx) ? <TopPickBadge tied={topTied} /> : null}
                      </div>
                      <div className="muted">
                        league avg <span className="mono">{fmt(r.leagueRef, 3)}</span> <span className="mono">{fmtEdge(r.edge, 3)}</span> edge
                      </div>
                    </div>

                    {width === null ? <span /> : (
                      <div className="meter" aria-label={`Predicted PPP bar for ${r.playType}`}>
                        <div style={{ width: `${width}%` }} />
                      </div>
                    )}

                    <div className="mono">{fmt(r.pppPred, 3)}</div>
                  </div>
                );
              })}
            </div>

            {/* Court map (simple, coach-friendly) */}
            <div style={{ marginTop: 14 }}>
              <div className="sectionTitle">
                <h2>Court map</h2>
                <span className="badge">Play diagram</span>
              </div>

              <div className="grid2">
                <div>
                  <label>
                    Play type
                    <select
                      className="input"
                      value={vizPlayType}
                      onChange={(e) => setVizPlayType(e.target.value)}
                      disabled={!rows.length}
                    >
                      {rows.length ? (
                        rows.map((rr) => (
                          <option key={rr.playType} value={rr.playType}>
                            {rr.playType}
                          </option>
                        ))
                      ) : (
                        <option value="">Run baseline first…</option>
                      )}
                    </select>
                  </label>

                  <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 10 }}>
                    <button className="btn" type="button" onClick={() => runViz()} disabled={!vizReady || vizLoading}>
                      <Icon name="map" /> {vizLoading ? "Generating…" : "Generate map"}
                    </button>

                    <button
                      className="btn"
                      type="button"
                      disabled={!vizReady}
                      onClick={() => authenticatedDownload(getPdfUrlForPlayType(vizPlayType)).catch(e => setError(String(e)))}
                    >
                      <Icon name="pdf" /> Download court diagram
                    </button>
                  </div>

                  {vizError ? <div className="error">{vizError}</div> : null}
                  {mapNotice ? (
                    <p className="muted">{mapNotice}</p>
                  ) : currentViz?.caption ? (
                    <p className="muted" style={{ marginTop: 10 }}>
                      {currentViz.caption}
                    </p>
                  ) : (
                    <p className="muted" style={{ marginTop: 10 }}>
                      Generate a map to attach a clean visual to your recommendation.
                    </p>
                  )}
                </div>

                <div>
                  {mapNotice ? null : !currentViz ? (
                    <div
                      style={{
                        borderRadius: 14,
                        border: "1px dashed rgba(15,23,42,0.18)",
                        padding: 12,
                        background: "rgba(255,255,255,0.7)",
                      }}
                    >
                      <p className="muted" style={{ margin: 0 }}>
                        No map yet. Generate a map for the selected play type.
                      </p>
                    </div>
                  ) : (
                    <div className="imgFrame">
                      <img src={`data:image/png;base64,${currentViz.image_base64}`} alt={`Court map for ${vizPlayType}`} />
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Details (kept for defense / trust, but not in the main coach flow) */}
            <details style={{ marginTop: 14 }}>
              <summary style={{ cursor: "pointer", fontWeight: 900, color: "rgba(15,23,42,0.9)" }}>
                Show details table
              </summary>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 10 }}>
                <button className="btn" type="button" onClick={() => setShowMath((v) => !v)}>
                  {showMath ? "Hide raw fields" : "Show raw fields"}
                </button>
              </div>

              <div className="tableWrap">
                <table>
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Play Type</th>
                      <th>Edge</th>
                      <th>League avg</th>
                      <th>Pred PPP</th>
                      <th>Our PPP (shrunk)</th>
                      <th>Opp Allowed (shrunk)</th>
                      <th>Gap</th>
                      {showMath ? (
                        <>
                          <th>Poss (our)</th>
                          <th>Poss% (our)</th>
                          <th>Shrink wt (our)</th>
                          <th>Shrink wt (opp)</th>
                          <th>League PPP (off)</th>
                          <th>League PPP (def)</th>
                        </>
                      ) : null}
                      <th>Rationale</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, idx) => {
                      const raw = r.raw ?? {};
                      return (
                        <tr key={`${r.playType}-${idx}`} className={topPicks.has(idx) ? "topPickRow" : undefined}>
                          <td>{r.pppPred === null ? "Unranked" : idx + 1}</td>
                          <td style={{ fontWeight: 900 }}>{r.playType}</td>
                          <td>{fmtEdge(r.edge, 3)}</td>
                          <td>{fmt(r.leagueRef, 3)}</td>
                          <td>{fmt(r.pppPred, 3)}</td>
                          <td>{fmt(r.pppOff, 3)}</td>
                          <td>{fmt(r.pppDef, 3)}</td>
                          <td>{fmt(r.pppGap, 3)}</td>

                          {showMath ? (
                            <>
                              <td>{fmt(raw.POSS_OFF, 0)}</td>
                              <td>{safePct(raw.POSS_PCT_OFF)}</td>
                              <td>{fmt(raw.SHRINK_WEIGHT_OFF ?? raw.RELIABILITY_WEIGHT_OFF, 3)}</td>
                              <td>{fmt(raw.SHRINK_WEIGHT_DEF ?? raw.RELIABILITY_WEIGHT_DEF, 3)}</td>
                              <td>{fmt(raw.PPP_LEAGUE_OFF, 3)}</td>
                              <td>{fmt(raw.PPP_LEAGUE_DEF, 3)}</td>
                            </>
                          ) : null}

                          <td style={{ whiteSpace: "normal", minWidth: 360 }}>{r.rationale}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </details>
          </>
        )}
      </div>

      {/* ✅ More info (all explanations live here, at the bottom) */}
      <details className="moreInfo">
        <summary>How these rankings work</summary>

        <div style={{ marginTop: 10, display: "grid", gap: 10 }}>
          <div className="card" style={{ padding: 12 }}>
            <div className="sectionTitle" style={{ marginBottom: 6 }}>
              <h2>How the baseline works</h2>
              <span className="badge">Explainability</span>
            </div>

            <p className="muted" style={{ lineHeight: 1.55 }}>
              <span className="mono">
                {baselineInfo?.formula ?? "PPP_PRED = w_off * PPP_OFF_SHRUNK + w_def * PPP_DEF_SHRUNK"}
              </span>
            </p>

            <p className="muted" style={{ lineHeight: 1.55, marginTop: 8 }}>
              <strong>Why shrinkage?</strong>{" "}
              {baselineInfo?.whyShrinkage ??
                "It reduces small-sample noise so play types with few possessions don’t look unrealistically good or bad."}
            </p>
          </div>

          {baselineInfo?.definitions ? (
            <div className="card" style={{ padding: 12 }}>
              <div className="sectionTitle" style={{ marginBottom: 6 }}>
                <h2>Definitions</h2>
                <span className="badge">Terms</span>
              </div>

              <div style={{ display: "grid", gap: 8 }}>
                {Object.entries(baselineInfo.definitions).map(([kk, vv]) => (
                  <div key={kk} className="muted" style={{ lineHeight: 1.55 }}>
                    <span className="mono">{kk}</span>: {vv}
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          <div className="card" style={{ padding: 12 }}>
            <div className="sectionTitle" style={{ marginBottom: 6 }}>
              <h2>What happens when you run this</h2>
              <span className="badge">Backend</span>
            </div>

            <ul className="muted" style={{ paddingLeft: 18, margin: 0, lineHeight: 1.65 }}>
              <li>Frontend sends: season, our team, opponent, k, and weights.</li>
              <li>Backend computes shrunk offense PPP (our) by play type.</li>
              <li>Backend computes shrunk defense-allowed PPP (opponent) by play type.</li>
              <li>Baseline prediction applies the weighted blend and sorts descending.</li>
              <li>Response includes Top-K rows + rationale + raw fields (optional).</li>
            </ul>
          </div>
        </div>
      </details>
    </section>
  );
}
