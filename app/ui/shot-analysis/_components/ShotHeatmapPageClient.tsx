// Shot heatmap page UI.

"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import styles from "../../data-explorer/AnalystWorkspace.module.css";
import { useShotResult } from "./useShotResult";
import { loadShotOptions } from "./shotOptions";
import { heatmapPresetFilters, type HeatmapPreset } from "./heatmapPresets";
import { ShotHeatmapCounts } from "./ShotHeatmapCounts";
import { useAccountTeam } from "../../_shared/useAccountTeam";
import { shotHeatmapExportUrl } from "../../../domain/shot-heatmap-export";
import { fetchShotHeatmap } from "../../../services/shotAnalysis";

type Meta = {
  seasons: string[];
  teams: string[];
  shotTypes: string[];
  zones: string[];
  teamNames?: Record<string, string>;
};

type HeatmapResponse = {
  image_base64: string;
  caption?: string;
  n_shots?: number;
  // keep open-ended so we don't TS-break if backend adds fields
  [k: string]: any;
};

function clamp(n: number, lo: number, hi: number) {
  // Keeps numeric inputs within safe bounds so we don’t request absurd backend jobs.
  return Math.max(lo, Math.min(hi, n));
}

function safeLocalGet(key: string) {
  // localStorage can throw in some environments (Safari privacy / disabled storage).
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeLocalSet(key: string, value: string) {
  // Same reason as safeLocalGet: never let storage errors break the page.
  try {
    localStorage.setItem(key, value);
  } catch {
    // ignore
  }
}

function normalizeLabel(abbr: string, teamNames?: Record<string, string>) {
  // Converts "TOR" -> "TOR — Toronto Raptors" when name mapping exists.
  const name = teamNames?.[abbr];
  return name ? `${abbr} — ${name}` : abbr;
}

/** Builds a court map for the submitted filters and keeps the download tied to the completed result. */
export default function ShotHeatmapPage() {
  const [meta, setMeta] = useState<Meta | null>(null);

  // Core filters (these map directly to the heatmap endpoint params).
  const [season, setSeason] = useState<string>("");
  const [team, setTeam] = useState<string>("");

  // SCRUM-842: the account team is the only input pre-filled, and only when blank.
  const accountTeam = useAccountTeam(meta?.teams);
  useEffect(() => {
    if (accountTeam) setTeam((prev) => prev || accountTeam);
  }, [accountTeam]);
  const [opp, setOpp] = useState<string>("");
  const [shotType, setShotType] = useState<string>("");
  const [zone, setZone] = useState<string>("");
  const [maxShots, setMaxShots] = useState<number>(35000);

  const [autoRender, setAutoRender] = useState<boolean>(false);
  const [inputError, setInputError] = useState<string | null>(null);
  const [metadataError, setMetadataError] = useState<string | null>(null);
  const [metadataAttempt, setMetadataAttempt] = useState(0);
  const inputs = { season, team, opp, shotType, zone, maxShots };
  const query = useShotResult<typeof inputs, HeatmapResponse>(inputs);
  const { loading } = query;
  const error = metadataError ?? inputError ?? query.error;
  const heatmap = !error ? query.result : null;
  const didInitRef = useRef(false);

  // Load meta + restore saved settings (one-time restore guarded by didInitRef).
  useEffect(() => {
    let cancelled = false;
    setMetadataError(null);

    (async () => {
      try {
        const merged = await loadShotOptions();

        if (cancelled) return;

        setMeta(merged);

        // Restore saved inputs once so users can refresh and keep their last state.
        if (!didInitRef.current) {
          didInitRef.current = true;

          const saved = safeLocalGet("nbaPlayRanker_shotHeatmap_v1");
          if (saved) {
            try {
              const parsed = JSON.parse(saved);
              setSeason(merged.seasons.includes(parsed.season) ? parsed.season : "");
              setTeam(merged.teams.includes(parsed.team) ? parsed.team : "");
              setOpp(merged.teams.includes(parsed.opp) && parsed.opp !== parsed.team ? parsed.opp : "");
              setShotType(merged.shotTypes.includes(parsed.shotType) ? parsed.shotType : "");
              setZone(merged.zones.includes(parsed.zone) ? parsed.zone : "");
              const savedCap = Number(parsed.maxShots);
              setMaxShots(Number.isInteger(savedCap) && savedCap >= 1000 && savedCap <= 100000 ? savedCap : 35000);
              // SCRUM-843: auto-render always starts off, so nothing runs on page load.
            } catch {
              // ignore malformed stored data
            }
          }
        }

      } catch (e: any) {
        if (!cancelled) setMetadataError(e?.message ?? "Shot filters could not be loaded.");
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [metadataAttempt]);

  // Persist inputs so the page remembers your last “comparison setup.”
  useEffect(() => {
    // Initial defaults must not overwrite saved filters before metadata loads.
    if (!didInitRef.current) return;
    safeLocalSet(
      "nbaPlayRanker_shotHeatmap_v1",
      JSON.stringify({ season, team, opp, shotType, zone, maxShots, autoRender })
    );
  }, [season, team, opp, shotType, zone, maxShots, autoRender]);

  const subtitle = (() => {
    if (!query.inputs) return "";
    const { team, opp, season, shotType, zone, maxShots } = query.inputs;
    const parts = [
      `${normalizeLabel(team, meta?.teamNames)} vs ${normalizeLabel(opp, meta?.teamNames)}`,
      `Season: ${season || "—"}`,
    ];
    if (shotType) parts.push(`Shot Type: ${shotType}`);
    if (zone) parts.push(`Zone: ${zone}`);
    parts.push(`Max Shots: ${maxShots.toLocaleString()}`);
    return parts.join(" • ");
  })();

  // We require season + team + opponent so the backend has a defined matchup context.
  const canRun = Boolean(meta && season && team && opp && team !== opp);

  async function run() {
    setInputError(null);
    if (!canRun) {
      setInputError("Select a season and two different teams.");
      return;
    }
    if (!Number.isInteger(maxShots) || maxShots < 1000 || maxShots > 100000) {
      setInputError("Max shots must be a whole number from 1,000 to 100,000.");
      return;
    }
    await query.run(async ({ season, team, opp, shotType, zone, maxShots }) => {
      return await fetchShotHeatmap({
        season,
        team,
        opp,
        shotType: shotType || undefined,
        zone: zone || undefined,
        maxShots,
      });

    });
  }

  // Auto-render mode: rerender on any input change, but debounce to protect the backend.
  useEffect(() => {
    if (!autoRender) return;
    if (!canRun) return;

    const t = setTimeout(() => {
      run();
    }, 350);

    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRender, season, team, opp, shotType, zone, maxShots]);

  function swapTeams() {
    // Simple matchup flip for quick A/B comparisons.
    setTeam(opp);
    setOpp(team);
  }

  function resetFilters() {
    // Reset clears every choice (SCRUM-841).
    if (!meta) return;
    setSeason("");
    setTeam("");
    setOpp("");
    setShotType("");
    setZone("");
    setMaxShots(35000);
    query.reset();
    setInputError(null);
  }

  function applyPreset(preset: HeatmapPreset) {
    const filters = heatmapPresetFilters(preset, meta?.zones ?? []);
    if (!filters) return;
    setShotType(filters.shotType);
    setZone(filters.zone);
  }

  const presets = useMemo(
    () => [
      { key: "ALL" as const, label: "All shots" },
      { key: "RIM" as const, label: "Rim pressure" },
      { key: "CORNER_3" as const, label: "Corner 3s" },
      { key: "ABOVE_BREAK_3" as const, label: "Above-break 3s" },
      { key: "MIDRANGE" as const, label: "Midrange" },
    ],
    []
  );

  const downloadUrl = heatmap && query.inputs ? shotHeatmapExportUrl(query.inputs, heatmap.dataset_version) : null;

  return (
    <div className={`page ${styles.workspace}`} style={{ paddingBottom: 56 }}>
      <header className={styles.header}>
        <h1>Shot Heatmap</h1>
        <p className="muted">See where a team took its shots against one opponent, including regular-season and playoff games.</p>
        <Link href="/shot-plan">Back to Shot Analysis</Link>
      </header>

      <section className="card">
        <h2>Filters</h2>
        <div className="form-grid">
          <label>
            Season
            <select className="input" value={season} onChange={(e) => setSeason(e.target.value)} disabled={!meta?.seasons?.length}>
              <option value="" disabled>Choose a season</option>
              {(meta?.seasons ?? []).map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>

          <label>
            Team
            <select className="input" value={team} onChange={(e) => { setTeam(e.target.value); if (opp === e.target.value) setOpp(""); setInputError(null); }} disabled={!meta?.teams?.length}>
              <option value="" disabled>Choose a team</option>
              {(meta?.teams ?? []).map((t) => (
                <option key={t} value={t}>
                  {normalizeLabel(t, meta?.teamNames)}
                </option>
              ))}
            </select>
          </label>

          <label>
            Opponent
            <select className="input" value={opp} onChange={(e) => setOpp(e.target.value)} disabled={!meta?.teams?.length}>
              <option value="" disabled>Choose an opponent</option>
              {(meta?.teams ?? []).filter((t: string) => t !== team).map((t) => (
                <option key={t} value={t}>
                  {normalizeLabel(t, meta?.teamNames)}
                </option>
              ))}
            </select>
          </label>

          <div style={{ display: "flex", alignItems: "flex-end" }}>
            <button className="btn btn--secondary" type="button" onClick={swapTeams} disabled={!team || !opp}>
              Swap teams ↔
            </button>
          </div>

          <label>
            Shot type (optional)
            <select
              className="input"
              value={shotType}
              onChange={(e) => setShotType(e.target.value)}
              disabled={!meta?.shotTypes?.length}
            >
              <option value="">All</option>
              {(meta?.shotTypes ?? []).map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </label>

          <label>
            Zone (optional)
            <select className="input" value={zone} onChange={(e) => setZone(e.target.value)} disabled={!meta?.zones?.length}>
              <option value="">All</option>
              {(meta?.zones ?? []).map((z) => (
                <option key={z} value={z}>
                  {z}
                </option>
              ))}
            </select>
          </label>

          <label>
            Max shots
            <input
              type="number"
              className="input"
              min={1000}
              max={100000}
              step={1000}
              value={maxShots}
              onChange={(e) => setMaxShots(clamp(Number(e.target.value || "0"), 1000, 100000))}
            />
            <div className="help">
              Larger sets are sampled to this limit.
            </div>
          </label>
        </div>

        <div className={styles.tools} role="group" aria-label="Zone presets">
          <div className={styles.toolbar}>
            <strong>Zone presets</strong>
            {presets.map(p => {
              const filters = meta && heatmapPresetFilters(p.key, meta.zones);
              const selected = Boolean(filters && filters.shotType === shotType && filters.zone === zone);
              return <button key={p.key} type="button" className={selected ? "btn primary" : "btn btn--secondary"}
                aria-pressed={selected} disabled={!filters} onClick={() => applyPreset(p.key)}
                title={!filters ? "This zone is unavailable" : undefined}>
                {p.label}
              </button>;
            })}
          </div>
        </div>
        <div className={styles.toolbar} style={{ marginTop: 16 }}>
          <button className="btn primary" onClick={() => run()} disabled={loading || !canRun}>
            {loading ? "Rendering…" : "Render"}
          </button>
          <button className="btn btn--secondary" type="button" onClick={resetFilters} disabled={!meta}>
            Reset
          </button>
          <label>
            <input type="checkbox" checked={autoRender} onChange={e => setAutoRender(e.target.checked)} />
            {" "}Auto-render on change
          </label>
        </div>

        {error ? (
          <p role="alert" className="error" style={{ marginTop: 12 }}>
            {error}
              {metadataError && <button className="btn btn--secondary" type="button" onClick={() => setMetadataAttempt(value => value + 1)}>Retry filters</button>}
          </p>
        ) : null}
        {query.changed && <p role="status">Filters changed. Render again to see and download the updated heatmap.</p>}
      </section>

      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
          <div>
            <h2 style={{ marginBottom: 6 }}>Heatmap</h2>
            {subtitle && <p className="muted">{subtitle}</p>}
          </div>

          {heatmap?.image_base64 ? (
            <div className={styles.toolbar}>
              {downloadUrl ? <a
                className="btn btn--secondary"
                href={downloadUrl}
                target="_blank"
                rel="noopener noreferrer"
                title="Downloads the displayed filters and data version. Any download error opens in a new tab."
              >
                Download PNG
              </a> : <span role="status">Render again to enable PNG download.</span>}
              <button
                className="btn btn--secondary"
                type="button"
                onClick={async () => {
                  // Copies filter context so you can paste it into notes/defense slides.
                  try {
                    await navigator.clipboard.writeText(subtitle);
                  } catch {
                    // ignore
                  }
                }}
                title="Copies the filters used to render this image"
              >
                Copy summary
              </button>
            </div>
          ) : null}
        </div>

        <p className={styles.notice}>Color shows attempt counts, not shooting percentage.</p>
        {!heatmap?.image_base64 ? (
          <div className="muted" style={{ padding: "14px 0" }}>
            {loading ? "Rendering…" : "Choose a season, team and opponent, then select Render."}
          </div>
        ) : (
          <div className="viz" style={{ display: "grid", gap: 10 }}>
            <div
              style={{
                borderRadius: 14,
                overflow: "hidden",
                border: "1px solid rgba(255,255,255,0.12)",
                background: "rgba(255,255,255,0.03)",
              }}
            >
              {/* We use <img> because the backend already returns a base64 PNG string. */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`data:image/png;base64,${heatmap.image_base64}`}
                alt="Shot heatmap"
                style={{ width: "100%", maxWidth: 980, height: "auto", display: "block", margin: "0 auto" }}
              />
            </div>

            {heatmap.caption ? (
              <div className="muted" style={{ fontSize: 13 }}>
                {heatmap.caption}
              </div>
            ) : null}

            <ShotHeatmapCounts heatmap={heatmap} />
          </div>
        )}
        <details className={styles.tools}>
          <summary>How shots are shown</summary>
          <p>Makes and misses are included. Shots face the attacking basket. Attempts beyond the displayed half court are counted separately.</p>
        </details>
      </section>
    </div>
  );
}
