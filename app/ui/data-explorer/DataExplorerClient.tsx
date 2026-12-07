// app/ui/data-explorer/DataExplorerClient.tsx
//
// Data Explorer UI subsystem component
// Extracted from the page for better architecture organization

"use client";

import styles from "./AnalystWorkspace.module.css";
import { useSearchParams } from "next/navigation";
import AnalystDatasetHeader from "../analytics/AnalystDatasetHeader";
import React, { useEffect, useMemo, useRef, useState } from "react";
import DataQualityPanel from "./DataQualityPanel";
import type { ReloadDataset } from "../../domain/dataset-reload";
import DatasetMetadataPanel from "./DatasetMetadataPanel";
import ShotDataExplorer from "./ShotDataExplorer";
import { playtypeName } from "../../domain/playtype-dashboard";
import SavedQueriesPanel from "./SavedQueriesPanel";
import SeasonMultiSelect from "../_shared/components/SeasonMultiSelect";
import ExportIcon from "../_shared/components/ExportIcon";
import { parseSeasonSelection, seasonSelectionLabel } from "../../domain/season-selection";
import type { FilterOptions, QueryDefinition, SavedQuery, SavedQueryDataset } from "../../domain/saved-query";
import {
  authenticatedDownload,
  fetchMetaOptions,
  fetchPipelineInfo,
  fetchTeamPlaytypesPreview,
  getTeamPlaytypesCsvUrl,
} from "../../services/dataExplorer";

type MetaOptions = {
  seasons: string[];
  teams: string[];
  teamNames?: Record<string, string>;
  playTypes?: string[];
  sides?: string[];
  hasMlPredictions?: boolean;
  _fallback?: boolean;
};

type PipelineInfo = {
  dataSource?: string;
  etl?: any;
  cleaning_and_aggregation?: string[];
  modeling?: string[];
};

type TeamPlayRow = Record<string, any>;

function fmtNum(v: any, digits = 3) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n.toFixed(digits);
}

function fmtInt(v: any) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return String(Math.round(n));
}

// localStorage can throw in some environments (private mode / blocked storage),
// so I wrap reads/writes to keep the page from crashing over a preference.
function safeLocalGet(key: string) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeLocalSet(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // If storage is blocked, I just skip saving prefs. Not worth breaking the page.
  }
}

const DATASET_KEY = "nbaPlayRanker_dataExplorer_dataset";
/** Play types with fewer possessions than this are too small a sample to be useful, so they are left out. */
export const MIN_POSSESSIONS = 25;
/** The preview shows this many rows; Export CSV has every matching row. */
export const PREVIEW_ROWS = 10;
/** All matching rows are loaded so sorting covers the whole result, not just the first page. */
const FETCH_LIMIT = 10000;

/** The URL identifies the dataset, including when opening a saved query or using Back. */
export default function DataExplorerClient({ initialDataset = "synergy" }: { initialDataset?: SavedQueryDataset } = {}) {
  const searchParams = useSearchParams();
  const linkedDataset = searchParams?.get("dataset");
  const dataset = linkedDataset === "shots" || linkedDataset === "synergy" ? linkedDataset : initialDataset;
  const [pendingReload] = useState<ReloadDataset | null>(null);
  const [synergyRevision, setSynergyRevision] = useState(0);
  const [shotsRevision] = useState(0);
  const [metadataRevision, setMetadataRevision] = useState(-1);
  const [metadataError, setMetadataError] = useState("");
  const loadedMetadata = useRef(false);
  const synergyReloading = pendingReload === "synergy";
  const synergyBlocked = synergyReloading || metadataRevision !== synergyRevision;
  useEffect(() => {
    if (linkedDataset === "shots" || linkedDataset === "synergy") {
      safeLocalSet(DATASET_KEY, linkedDataset);
      return;
    }
    // Record the first dataset in the URL so Back restores the same view.
    const url = new URL(window.location.href);
    url.searchParams.set("dataset", safeLocalGet(DATASET_KEY) === "shots" ? "shots" : "synergy");
    window.history.replaceState(null, "", url);
  }, [linkedDataset]);

  function switchDataset(next: SavedQueryDataset) {
    const url = new URL(window.location.href);
    url.searchParams.set("dataset", next);
    window.history.pushState(null, "", url);
  }
  const [meta, setMeta] = useState<MetaOptions>({
    seasons: [],
    teams: [],
    playTypes: [],
    sides: ["offense", "defense"],
    hasMlPredictions: false,
  });

  const [pipeline, setPipeline] = useState<PipelineInfo | null>(null);

  const [season, setSeason] = useState<string>("");
  const [team, setTeam] = useState<string>("");
  const [side, setSide] = useState<string>("");
  const [playType, setPlayType] = useState<string>(""); // blank means “all play types”
  const minPoss = MIN_POSSESSIONS;
  const limit = FETCH_LIMIT;
  const [rows, setRows] = useState<TeamPlayRow[]>([]);
  const [totalRows, setTotalRows] = useState<number>(0);
  const [returnedRows, setReturnedRows] = useState<number>(0);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  // UI-only presentation controls
  const [sortKey, setSortKey] = useState<string>("PPP");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const search = "";

  // Prevents stale responses when filters change rapidly.
  const requestIdRef = useRef(0);
  const didInitRef = useRef(false);
  useEffect(() => {
    let cancelled = false;
    if (dataset !== "synergy") return;
    setMetadataRevision(-1);
    setMetadataError("");
    setPipeline(null);
    if (synergyReloading) return;
    // Pipeline notes are optional and must not hold up the refreshed table.
    void fetchPipelineInfo().then(value => { if (!cancelled) setPipeline(value); }).catch(() => {});
    async function init() {
      try {
        const m = await fetchMetaOptions();
        if (cancelled) return;
        if (m._fallback) throw new Error("Play-type options could not be refreshed.");
        // SCRUM-841: keep the analyst's own choices if they still exist; never pre-select one.
        const seasons = m.seasons ?? [], teams = m.teams ?? [];
        const sides = m.sides?.length ? m.sides : ["offense", "defense"];
        setMeta(m);
        setSeason(previous => seasons.includes(previous) ? previous : "");
        setTeam(previous => teams.includes(previous) ? previous : "");
        setSide(previous => sides.includes(previous) ? previous : "");
        setPlayType(previous => m.playTypes?.includes(previous) ? previous : "");
        loadedMetadata.current = true;
        setMetadataRevision(synergyRevision);
      } catch {
        if (!cancelled) setMetadataError("Could not refresh the play-type view. Retry the view below; another dataset reload is not needed.");
      }
    }
    void init();
    return () => { cancelled = true; };
  }, [dataset, synergyRevision, synergyReloading]);
  // Restore UI prefs (purely convenience)
  // This does NOT change the API itself — it only restores how I was viewing the table last time.
  useEffect(() => {
    if (didInitRef.current) return;
    didInitRef.current = true;

    const raw = safeLocalGet("nbaPlayRanker_dataExplorer_v1");
    if (!raw) return;

    try {
      const p = JSON.parse(raw);
      const sk = String(p.sortKey ?? "PPP");
      const sd = String(p.sortDir ?? "desc") as "asc" | "desc";
      const pl = String(p.playType ?? "");
      const si = String(p.side ?? side);

      if (sd === "asc" || sd === "desc") setSortDir(sd);
      setSortKey(sk);
      if (si) setSide(si);
      setPlayType(pl);
    } catch {
      // If prefs are corrupted, I ignore them and fall back to defaults.
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Save UI prefs any time the user changes view settings (again: UI-only).
  useEffect(() => {
    safeLocalSet(
      "nbaPlayRanker_dataExplorer_v1",
      JSON.stringify({
        sortKey,
        sortDir,
        playType,
        side,
      })
    );
  }, [sortKey, sortDir, playType, side]);
  // Fetch when API-facing filters change; UI search/sort is client-side only.
  useEffect(() => {
    let cancelled = false;

    async function run() {

      setRows([]);
      setTotalRows(0);
      setReturnedRows(0);
      if (dataset !== "synergy" || !season || synergyBlocked) { setLoading(false); return; }

      const myId = ++requestIdRef.current;

      try {
        setLoading(true);
        setError(null);

        const resp = await fetchTeamPlaytypesPreview({
          season,
          team: team || undefined, // if blank, I treat it as “all teams”
          side: side || undefined,
          playType: playType || undefined,
          minPoss,
          limit,
        });

        if (cancelled) return;
        if (requestIdRef.current !== myId) return;

        setTotalRows(Number(resp.total_rows ?? 0));
        setReturnedRows(Number(resp.returned_rows ?? 0));
        setRows(Array.isArray(resp.rows) ? resp.rows : []);
      } catch (e: any) {
        console.error(e);
        if (!cancelled && requestIdRef.current === myId) {
          setError(e?.message ?? "Unable to load data.");
          setRows([]);
          setTotalRows(0);
          setReturnedRows(0);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    run();
    return () => {
      cancelled = true;
    };
  }, [dataset, season, team, side, playType, minPoss, limit, synergyRevision, synergyBlocked]);
  const csvUrl = useMemo(() => {
    return getTeamPlaytypesCsvUrl({
      season: season || undefined,
      team: team || undefined,
      side: side || undefined,
      playType: playType || undefined,
      minPoss,
    });
  }, [season, team, side, playType, minPoss, limit]);

  async function exportCsv() {
    if (!season || exporting || synergyBlocked || loading) return;
    setExporting(true);
    setExportError(null);
    try {
      await authenticatedDownload(
        csvUrl,
        `team_playtypes_${parseSeasonSelection(season).join("+")}_${team || "all"}_${side || "all"}.csv`
      );
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Unable to export CSV. Please try again.");
    } finally {
      setExporting(false);
    }
  }

  const columns = useMemo(() => {
    const base = [
      { key: "SEASON", label: "Season" },
      { key: "TEAM_ABBREVIATION", label: "Team" },
      { key: "PLAY_TYPE", label: "Play Type" },
      { key: "SIDE", label: "Side" },
      { key: "POSS", label: "Possessions" },
      { key: "POSS_PCT", label: "Usage %" },
      { key: "PPP", label: "PPP" },
      { key: "EFG_PCT", label: "eFG%" },
      { key: "TOV_POSS_PCT", label: "TOV%" },
      { key: "FT_POSS_PCT", label: "FT%" },
    ];

    const keysInData = new Set(Object.keys(rows?.[0] ?? {}));
    // Season and team columns only appear when the table mixes several of them.
    const multiSeason = parseSeasonSelection(season).length > 1;
    return base.filter((c) => keysInData.has(c.key)
      && (c.key !== "SEASON" || multiSeason)
      && (c.key !== "TEAM_ABBREVIATION" || !team));
  }, [rows, season, team]);

  // Helper label so the header reads nicely (“All teams” vs “TOR (Raptors)”)
  const teamLabel = useMemo(() => {
    if (!team) return "All teams";
    const name = meta.teamNames?.[team];
    return name ? `${team} (${name})` : team;
  }, [meta.teamNames, team]);
  // Client-side search + sort on already-fetched rows.
  const viewRows = useMemo(() => {
    if (synergyBlocked) return [];
    const list = Array.isArray(rows) ? rows : [];
    const q = search.trim().toLowerCase();

    const filtered = q
      ? list.filter((r) => {
          const pt = `${String(r.PLAY_TYPE ?? "")} ${playtypeName(String(r.PLAY_TYPE ?? ""))}`.toLowerCase();
          const sd = String(r.SIDE ?? "").toLowerCase();
          const tm = String(r.TEAM_ABBREVIATION ?? "").toLowerCase();
          return pt.includes(q) || sd.includes(q) || tm.includes(q);
        })
      : list;

    const key = sortKey;
    const dir = sortDir;

    const sorted = [...filtered].sort((a, b) => {
      const av = a?.[key];
      const bv = b?.[key];

      const an = Number(av);
      const bn = Number(bv);

      const bothNum = Number.isFinite(an) && Number.isFinite(bn);
      if (bothNum) return dir === "asc" ? an - bn : bn - an;

      const as = String(av ?? "");
      const bs = String(bv ?? "");
      return dir === "asc" ? as.localeCompare(bs) : bs.localeCompare(as);
    });

    return sorted;
  }, [rows, search, sortKey, sortDir, synergyBlocked]);
  // SCRUM-771: the current Synergy view as a saved query, and opening one back.
  const synergyQuery = useMemo<QueryDefinition>(
    () => ({
      dataset: "synergy",
      filters: { season, team, side, playType, minPoss, search },
      sortKey,
      sortDir,
      rowLimit: limit,
    }),
    [season, team, side, playType, minPoss, search, sortKey, sortDir, limit]
  );
  const synergyOptions = useMemo<FilterOptions>(
    () => ({ season: meta.seasons, team: meta.teams, playType: meta.playTypes }),
    [meta.seasons, meta.teams, meta.playTypes]
  );
  const [pendingShots, setPendingShots] = useState<SavedQuery | null>(null);
  function openSynergyQuery(query: SavedQuery) {
    if (query.dataset === "shots") {
      setPendingShots(query);
      switchDataset("shots");
      return;
    }
    if (dataset !== "synergy") switchDataset("synergy");
    const f = query.filters;
    setSeason(String(f.season ?? ""));
    setTeam(String(f.team ?? ""));
    setSide(String(f.side ?? ""));
    setPlayType(String(f.playType ?? ""));
    setSortKey(query.sortKey ?? "PPP");
    setSortDir(query.sortDir ?? "desc");
  }

  if (dataset === "shots") {
    return (
      <div className={`page ${styles.workspace}`} style={{ paddingBottom: 56 }}>
        <AnalystDatasetHeader page="/data-explorer" dataset={dataset} />
        <ShotDataExplorer initialQuery={pendingShots} onOpenOther={openSynergyQuery}
          refreshVersion={shotsRevision} reloading={pendingReload === "pbp"} />
      </div>
    );
  }

  const seasonCount = parseSeasonSelection(season).length;
  const previewRows = viewRows.slice(0, PREVIEW_ROWS);

  return (
    <div className={`page ${styles.workspace}`} style={{ paddingBottom: 56 }}>
      <AnalystDatasetHeader page="/data-explorer" dataset={dataset} />

      {exportError && <p role="alert" className="card">{exportError}</p>}
      {metadataError ? <section className="card" role="alert"><p>{metadataError}</p>
        <button className="btn btn--secondary" type="button" onClick={() => setSynergyRevision(value => value + 1)}>Retry view</button></section>
        : synergyBlocked ? <p className="card" role="status">{synergyReloading ? "Reloading play-type data…" : "Refreshing play-type options…"}</p> : null}

      {/* QUERY DATA */}
      <section className="card" style={{ marginTop: 14 }}>
        <div
          style={{
            display: "flex",
            alignItems: "baseline",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <h2 style={{ margin: 0, fontSize: 16 }}>Query data</h2>
          <button
            className="btn btn--secondary"
            type="button"
            onClick={() => {
              setSortKey("PPP");
              setSortDir("desc");
              setPlayType("");
              setSeason("");
              setTeam("");
              setSide("");
            }}
            title="Reset table and filter choices"
            disabled={loading}
          >
            Reset filters
          </button>
        </div>

        <form className={`form-grid ${styles.boldLabels}`} onSubmit={(e) => e.preventDefault()} style={{ marginTop: 10 }}>
          <SeasonMultiSelect seasons={meta.seasons ?? []} value={season} onChange={setSeason} />

          <label>
            Team (optional)
            <select className="input" value={team} onChange={(e) => setTeam(e.target.value)}>
              <option value="">All teams</option>
              {(meta.teams?.length ? meta.teams : []).map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>

          <label>
            Side
            <select className="input" value={side} onChange={(e) => setSide(e.target.value)}>
              <option value="">Both sides</option>
              {(meta.sides?.length ? meta.sides : ["offense", "defense"]).map((s) => (
                <option key={s} value={s}>
                  {s.charAt(0).toUpperCase() + s.slice(1)}
                </option>
              ))}
            </select>
          </label>

          <label>
            Play Type (optional)
            <select className="input" value={playType} onChange={(e) => setPlayType(e.target.value)}>
              <option value="">All play types</option>
              {(meta.playTypes?.length ? meta.playTypes : []).map((pt) => (
                <option key={pt} value={pt}>
                  {playtypeName(pt)}
                </option>
              ))}
            </select>
          </label>
        </form>

        <p className="muted" style={{ fontSize: 13, margin: "12px 0 0" }}>
          Play types with fewer than {MIN_POSSESSIONS} possessions are left out.
        </p>

        {/* Loading / Error states */}
        {loading && (
          <p className="muted" style={{ marginTop: 14 }}>
            Loading dataset preview…
          </p>
        )}

        {error && !loading && (
          <p role="alert" style={{ marginTop: 14, color: "#b91c1c", fontWeight: 600 }}>
            {error}
          </p>
        )}

        {!seasonCount && !synergyBlocked && (
          <p role="alert" data-testid="missing-inputs" style={{ marginTop: 14, color: "#b91c1c", fontWeight: 600 }}>
            Missing input: choose at least one season to build the table.
          </p>
        )}
        {!!season && !synergyBlocked && !loading && !error && rows.length === 0 && (
          <p className="muted" style={{ marginTop: 14 }}>
            No recorded play-type rows match these filters.
          </p>
        )}
      </section>

      <SavedQueriesPanel definition={synergyQuery} options={synergyOptions} onOpen={openSynergyQuery} />

      {/* TABLE */}
      <section className="card">
        <div
          style={{
            display: "flex",
            alignItems: "baseline",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <h2 style={{ margin: "6px 0 4px", fontSize: 16 }}>Preview table</h2>

          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
            <label style={{ fontSize: 13, display: "flex", gap: 8, alignItems: "center" }}>
              Sort
              <select
                className="input"
                style={{ width: 150 }}
                value={sortKey}
                onChange={(e) => setSortKey(e.target.value)}
                disabled={!columns.length}
              >
                {columns.map((c) => (
                  <option key={c.key} value={c.key}>
                    {c.label}
                  </option>
                ))}
              </select>
            </label>

            <button
              className="btn btn--secondary"
              type="button"
              onClick={() => setSortDir((d) => (d === "asc" ? "desc" : "asc"))}
              disabled={!columns.length}
              title="Change table sort direction"
            >
              {sortDir === "asc" ? "Asc ↑" : "Desc ↓"}
            </button>

            <button className="btn" type="button" onClick={exportCsv} disabled={!season || loading || exporting || synergyBlocked} aria-busy={exporting}>
              <ExportIcon />{exporting ? "Exporting…" : "Export play-type rows (CSV)"}
            </button>
          </div>
        </div>

        {season && !loading && !error && !synergyBlocked && rows.length > 0 ? (
          <p className="muted">
            {seasonSelectionLabel(season)} · {teamLabel} · {side ? side.charAt(0).toUpperCase() + side.slice(1) : "Both sides"} · showing {fmtInt(previewRows.length)} of {fmtInt(totalRows)} rows. Export CSV to get them all.
          </p>
        ) : null}
        {!loading && !error && previewRows.length > 0 ? (
          <div style={{ marginTop: 10, overflowX: "auto" }}>
            <table className="table">
              <thead>
                <tr>
                  <th>#</th>
                  {columns.map((c) => (
                    <th
                      key={c.key}
                      style={{ cursor: "pointer" }}
                      title="Sort this table"
                      onClick={() => {
                        // Sorting covers every loaded row; the preview then shows the top of the list.
                        if (sortKey === c.key) {
                          setSortDir((d) => (d === "asc" ? "desc" : "asc"));
                        } else {
                          setSortKey(c.key);
                          setSortDir("desc");
                        }
                      }}
                    >
                      {c.label}{" "}
                      {sortKey === c.key ? (
                        <span className="muted" style={{ fontSize: 11 }}>
                          {sortDir === "asc" ? "↑" : "↓"}
                        </span>
                      ) : null}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {previewRows.map((r, idx) => (
                  <tr key={`${r.SEASON}-${r.TEAM_ABBREVIATION}-${r.SIDE}-${r.PLAY_TYPE}-${idx}`}>
                    <td>{idx + 1}</td>

                    {columns.map((c) => {
                      const v = r[c.key];

                      // Fields that should read as integers in the table.
                      if (c.key === "POSS" || c.key === "GP") {
                        return <td key={c.key}>{Number.isFinite(Number(v)) ? fmtInt(v) : "—"}</td>;
                      }

                      // Percent-ish columns: I render as % for readability, but keep raw in the title tooltip.
                      if (c.key.endsWith("_PCT") || c.key === "POSS_PCT") {
                        const n = Number(v);
                        return (
                          <td key={c.key} title={Number.isFinite(n) ? String(n) : ""}>
                            {Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : "—"}
                          </td>
                        );
                      }

                      if (c.key === "SEASON" || c.key === "TEAM_ABBREVIATION") return <td key={c.key}>{String(v ?? "—")}</td>;

                      // Numeric fallback formatting.
                      if (typeof v === "number" || !isNaN(Number(v))) {
                        return <td key={c.key}>{fmtNum(v, 3)}</td>;
                      }

                      if (c.key === "PLAY_TYPE") return <td key={c.key}>{playtypeName(String(v ?? ""))}</td>;
                      if (c.key === "SIDE" && typeof v === "string") return <td key={c.key}>{v.charAt(0).toUpperCase() + v.slice(1)}</td>;
                      return <td key={c.key}>{String(v ?? "—")}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </section>

      {/* Reference details sit below the working area. */}
      {!synergyBlocked && <DatasetMetadataPanel key={`metadata-${synergyRevision}-${shotsRevision}`}
        preparation={pipeline?.cleaning_and_aggregation ?? [
          "Combine player records into team play-type totals, weighted by possessions.",
          "Recalculate each play type's share of team possessions.",
          "Reduce the influence of small samples when preparing recommendations.",
        ]} />}
      {!synergyBlocked && <DataQualityPanel key={`quality-${synergyRevision}`} />}
    </div>
  );
}
