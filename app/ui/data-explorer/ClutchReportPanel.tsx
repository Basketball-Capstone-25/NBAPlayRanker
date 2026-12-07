"use client";

// UI Layer — Data Explorer clutch report (SCRUM-629).
// Analysts pick a matchup and late-game situations, then compare both teams'
// shots, makes and points per shot by zone.

import ExportIcon from "../_shared/components/ExportIcon";
import React, { FormEvent, useEffect, useRef, useState } from "react";
import { contextHref } from "../../domain/game-situation";
import {
  clutchFilterProblem,
  clutchSituation,
  DEFAULT_CLUTCH,
  describeClutch,
  type ClutchFilters,
  type ClutchReport,
  type ZoneSplit,
} from "../../domain/clutch-report";
import {
  authenticatedDownload,
  clutchFilename,
  clutchReportUrl,
  fetchClutchReport,
  type ClutchFormat,
} from "../../services/clutch-report";

type Status = "idle" | "loading" | "ready" | "error";

export const TIME_OPTIONS = [30, 60, 120, 180, 300, 480, 720];

export type ClutchReportPanelProps = {
  seasons: readonly string[];
  teams: readonly string[];
  teamNames?: Record<string, string>;
  /** Starting season and team, usually the ones already picked in the Data Explorer. */
  season?: string;
  team?: string;
};

const SMALL_STYLE: React.CSSProperties = { background: "#fff4d6", color: "#7a4b00" };

function pps(split: ZoneSplit): string {
  return split.points_per_shot === null ? "—" : split.points_per_shot.toFixed(2);
}

function SplitCells({ split, threshold }: { split: ZoneSplit; threshold: number }) {
  const style = split.small_sample ? SMALL_STYLE : undefined;
  const title = split.small_sample ? `Fewer than ${threshold} shots` : undefined;
  return (
    <>
      <td style={style} title={title} data-small-sample={split.small_sample ? "true" : undefined}>{split.shots}</td>
      <td style={style} title={title}>{split.makes}</td>
      <td style={style} title={title}>{pps(split)}</td>
    </>
  );
}

const CELL: React.CSSProperties = { padding: "6px 10px", textAlign: "right" };

/** One team's shots by zone, with a total row. */
function TeamClutchTable({ heading, abbr, rows, total, threshold }: {
  heading: string; abbr: string; threshold: number;
  rows: { zone: string; label: string; split: ZoneSplit }[]; total: ZoneSplit;
}) {
  return (
    <div style={{ minWidth: 0 }}>
      <h3 style={{ margin: "10px 0 6px", fontSize: 16, fontWeight: 800 }}>{heading}</h3>
      <div style={{ overflowX: "auto" }}>
        <table aria-label={`Clutch shots by zone, ${abbr}`} style={{ borderCollapse: "collapse", fontSize: 13 }}>
          <thead>
            <tr>
              <th scope="col" style={{ ...CELL, textAlign: "left", paddingLeft: 0 }}>Zone</th>
              <th scope="col" style={CELL}>Shots</th>
              <th scope="col" style={CELL}>Makes</th>
              <th scope="col" style={CELL}>Pts/shot</th>
            </tr>
          </thead>
          <tbody style={{ fontVariantNumeric: "tabular-nums" }}>
            {rows.map((row) => (
              <tr key={row.zone}>
                <th scope="row" style={{ ...CELL, textAlign: "left", paddingLeft: 0, fontWeight: 600 }}>{row.label}</th>
                <SplitCells split={row.split} threshold={threshold} />
              </tr>
            ))}
            <tr style={{ fontWeight: 700, borderTop: "1px solid #e3e7ef" }}>
              <th scope="row" style={{ ...CELL, textAlign: "left", paddingLeft: 0 }}>All zones</th>
              <SplitCells split={total} threshold={threshold} />
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Our team and the opponent in separate tables; small samples are shaded, with the reason on hover. */
export function ClutchTable({ report }: { report: ClutchReport }) {
  const { team, opp } = report.filters;
  if (report.rows.length === 0) {
    return <p className="muted" style={{ fontSize: 13 }}>{report.message ?? "No shots match these situations."}</p>;
  }
  const threshold = report.small_sample_threshold;
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 280px), 1fr))", gap: 18 }}>
      <TeamClutchTable heading={`${team} (your team)`} abbr={team} threshold={threshold}
        rows={report.rows.map((r) => ({ zone: r.zone, label: r.label, split: r.team }))} total={report.totals.team} />
      <TeamClutchTable heading={`${opp} (opponent)`} abbr={opp} threshold={threshold}
        rows={report.rows.map((r) => ({ zone: r.zone, label: r.label, split: r.opp }))} total={report.totals.opp} />
    </div>
  );
}

/** Copy a Context ML link pre-set to this clutch situation; reports whether the copy worked. */
export async function copyClutchCoachLink(filters: ClutchFilters, origin: string, writeText: (text: string) => Promise<void>) {
  const url = new URL(contextHref(clutchSituation(filters)), origin).href;
  const reportKey = clutchReportUrl(filters);
  try {
    await writeText(url);
    return { url, reportKey, copied: true };
  } catch {
    return { url, reportKey, copied: false };
  }
}

type CoachLinkCopy = Awaited<ReturnType<typeof copyClutchCoachLink>>;

/** Confirms the copy, or shows the link to copy by hand if the browser blocked it. */
export function ClutchCoachLinkFeedback({ filters, copy }: { filters: ClutchFilters; copy: CoachLinkCopy | null }) {
  if (!copy || copy.reportKey !== clutchReportUrl(filters)) return null;
  return copy.copied ? <p role="status" className="muted" style={{ fontSize: 13 }}>Coach link copied.</p> :
    <label style={{ display: "grid", gap: 6, marginTop: 10, fontSize: 13 }}>
      Could not copy automatically. Select and copy this coach link:
      <input className="input" readOnly value={copy.url} onFocus={event => event.currentTarget.select()} />
    </label>;
}

/** PDF and CSV downloads of the report on screen. */
export function ClutchActions({ downloading, onDownload, downloadError = "" }: {
  filters?: ClutchFilters;
  downloading: "" | ClutchFormat;
  onDownload(format: ClutchFormat): void;
  /** A failed download is shown under the buttons and keeps the report on screen. */
  downloadError?: string;
}) {
  return (
    <>
    <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
      <button className="btn btn--secondary" type="button" disabled={!!downloading} onClick={() => onDownload("pdf")}>
        <ExportIcon />{downloading === "pdf" ? "Preparing PDF…" : "Export clutch report (PDF)"}
      </button>
      <button className="btn btn--secondary" type="button" disabled={!!downloading} onClick={() => onDownload("csv")}>
        <ExportIcon />{downloading === "csv" ? "Preparing CSV…" : "Export clutch report (CSV)"}
      </button>
    </div>
    {downloadError ? <p role="alert" style={{ fontSize: 13 }}>{downloadError}</p> : null}
    </>
  );
}

function toInt(value: string): number {
  return value.trim() === "" ? NaN : Number(value);
}

/** Late-game zone comparison for two teams, with PDF/CSV download. */
export default function ClutchReportPanel({ seasons, teams, teamNames, season = "", team = "" }: ClutchReportPanelProps) {
  const [draft, setDraft] = useState<ClutchFilters>({ season, team, opp: "", ...DEFAULT_CLUTCH });
  const [report, setReport] = useState<ClutchReport | null>(null);
  const [applied, setApplied] = useState<ClutchFilters | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [message, setMessage] = useState("");
  const [downloadError, setDownloadError] = useState("");
  const inFlight = useRef<AbortController | null>(null);
  const [downloading, setDownloading] = useState<"" | ClutchFormat>("");

  // Follow the explorer's season and team until the analyst changes them here.
  useEffect(() => {
    setDraft((d) => ({ ...d, season: d.season || season, team: d.team || team }));
  }, [season, team]);
  useEffect(() => () => inFlight.current?.abort(), []);

  const set = <K extends keyof ClutchFilters>(key: K, value: ClutchFilters[K]) => setDraft((d) => ({ ...d, [key]: value }));
  const label = (abbr: string) => (teamNames?.[abbr] ? `${abbr} — ${teamNames[abbr]}` : abbr);

  async function run(event: FormEvent) {
    event.preventDefault();
    const problem = clutchFilterProblem(draft);
    if (problem) {
      setStatus("error");
      setMessage(problem);
      return;
    }
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    const filters = { ...draft };
    setStatus("loading");
    setDownloadError("");
    setMessage("");
    try {
      const data = await fetchClutchReport(filters, controller.signal);
      if (controller.signal.aborted) return;
      setReport(data);
      setApplied(filters);
      setStatus("ready");
    } catch (error) {
      if (controller.signal.aborted) return;
      setReport(null);
      setApplied(null);
      setStatus("error");
      setMessage(error instanceof Error ? error.message : "The clutch report could not be built.");
    }
  }

  async function download(format: ClutchFormat) {
    if (!applied) return;
    setDownloading(format);
    setDownloadError("");
    try {
      // Uses the filters of the report on screen, not unsaved edits in the form.
      await authenticatedDownload(clutchReportUrl(applied, format), clutchFilename(applied, format));
    } catch (error) {
      setDownloadError(error instanceof Error ? error.message : "Download failed.");
    } finally {
      setDownloading("");
    }
  }

  return (
    <section className="card" aria-label="Clutch report" style={{ marginTop: 14 }}>
      <h2 style={{ margin: "6px 0 4px", fontSize: 16 }}>Clutch report</h2>
      <p className="muted" style={{ fontSize: 13, margin: 0 }}>
        Compare both teams&apos; late-game shots by zone from the play-by-play data. Margin is from each shooting team&apos;s side.
      </p>

      <form onSubmit={run} aria-label="Clutch situations" className="form-grid" style={{ marginTop: 10, gap: 10 }}>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          Season
          <select className="input" value={draft.season} onChange={(e) => set("season", e.target.value)}>
            <option value="">Choose a season</option>
            {seasons.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          Your team
          <select className="input" value={draft.team} onChange={(e) => set("team", e.target.value)}>
            <option value="">Choose your team</option>
            {teams.map((t) => <option key={t} value={t}>{label(t)}</option>)}
          </select>
        </label>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          Opponent
          <select className="input" value={draft.opp} onChange={(e) => set("opp", e.target.value)}>
            <option value="">Choose an opponent</option>
            {teams.filter((t) => t !== draft.team).map((t) => <option key={t} value={t}>{label(t)}</option>)}
          </select>
        </label>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          From period
          <select className="input" value={draft.periodFrom} onChange={(e) => set("periodFrom", Number(e.target.value))}>
            {[1, 2, 3, 4].map((p) => <option key={p} value={p}>{p === 4 ? "4th quarter + OT" : `Q${p} onward`}</option>)}
          </select>
        </label>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          Time left in period
          <select className="input" value={draft.secondsLeft} onChange={(e) => set("secondsLeft", Number(e.target.value))}>
            {TIME_OPTIONS.map((s) => <option key={s} value={s}>{s < 60 ? `${s} seconds or less` : `${s / 60} min or less`}</option>)}
          </select>
        </label>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          Margin from
          <input className="input" type="number" min={-40} max={40} value={Number.isNaN(draft.marginMin) ? "" : draft.marginMin}
            onChange={(e) => set("marginMin", toInt(e.target.value))} />
        </label>
        <label style={{ fontSize: 13, display: "grid", gap: 6 }}>
          Margin to
          <input className="input" type="number" min={-40} max={40} value={Number.isNaN(draft.marginMax) ? "" : draft.marginMax}
            onChange={(e) => set("marginMax", toInt(e.target.value))} />
        </label>
        <div style={{ display: "flex", alignItems: "end" }}>
          <button className="btn primary" type="submit" disabled={status === "loading"}>
            {status === "loading" ? "Building…" : "Build report"}
          </button>
        </div>
      </form>

      {status === "error" && message ? <p role="alert" style={{ fontSize: 13 }}>{message}</p> : null}
      {applied && report ? (
        <p className="muted" style={{ fontSize: 13 }}>
          {applied.team.toUpperCase()} vs {applied.opp.toUpperCase()}, {applied.season}: {describeClutch(applied)}.
        </p>
      ) : null}
      {status === "ready" && report ? <ClutchTable report={report} /> : null}
      {status === "ready" && applied ? <ClutchActions filters={applied} downloading={downloading} onDownload={download} downloadError={downloadError} /> : null}
    </section>
  );
}
