"use client";

// UI Layer — audit details for each dataset: version, original pull date, seasons and rows.
// Missing details are shown as not recorded rather than hidden.

import Link from "next/link";
import { useEffect, useState } from "react";
import { fetchDatasetCatalog } from "../../infrastructure/api-client";
import type { DatasetMetadata } from "../../infrastructure/dataset-catalog";

/** "About this data": the active dataset's version, pull date, seasons and rows, always visible. */
export default function DatasetMetadataPanel({ preparation = [] }: { preparation?: readonly string[] }) {
  const [datasets, setDatasets] = useState<DatasetMetadata[] | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setDatasets(null);
    fetchDatasetCatalog(controller.signal).then(setDatasets).catch(() => {
      if (!controller.signal.aborted) setError("Dataset metadata unavailable. Try again.");
    });
    return () => controller.abort();
  }, [attempt]);
  const active = datasets?.find(d => d.id === "synergy");
  const seasons = active?.seasons ?? [];
  return <section className="card" style={{ padding: 20, marginBottom: 16 }} aria-labelledby="dataset-details-heading">
    <h2 id="dataset-details-heading" style={{ margin: "0 0 8px", fontSize: 18 }}>About this data</h2>
    {error ? <p role="alert">{error} <button className="btn" onClick={() => setAttempt(x => x + 1)}>Retry</button></p> :
      !datasets ? <p role="status">Loading dataset details…</p> :
      !active || active.status === "unavailable" ? <p role="status">Audit metadata unavailable.</p> :
      <dl style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: "8px 18px", margin: 0 }}>
        <div><dt className="muted" style={{ fontSize: 12 }}>Source</dt><dd style={{ margin: 0, fontWeight: 600 }}>{active.source}</dd></div>
        <div><dt className="muted" style={{ fontSize: 12 }}>Seasons covered</dt><dd style={{ margin: 0, fontWeight: 600 }}>{seasons.length ? `${seasons[0]} to ${seasons[seasons.length - 1]} (${seasons.length})` : "Unavailable"}</dd></div>
        <div><dt className="muted" style={{ fontSize: 12 }}>Source rows</dt><dd style={{ margin: 0, fontWeight: 600 }}>{active.row_count?.toLocaleString() ?? "Unavailable"}</dd></div>
        <div><dt className="muted" style={{ fontSize: 12 }}>Pulled</dt><dd style={{ margin: 0, fontWeight: 600 }}>{active.pulled_at || "Not recorded"}</dd></div>
        <div style={{ gridColumn: "1 / -1" }}><dt className="muted" style={{ fontSize: 12 }}>Version</dt><dd style={{ margin: 0, overflowWrap: "anywhere" }}><code>{active.version || "Unavailable"}</code></dd></div>
      </dl>}
    {preparation.length ? <details style={{ marginTop: 10 }}>
      <summary>How this data is prepared</summary>
      <p className="muted">Player records are combined into team totals. The preview shows recorded statistics, not model predictions.</p>
      <ul className="muted">{preparation.map((step, i) => <li key={i}>{step}</li>)}</ul>
    </details> : null}
    <p style={{ margin: "10px 0 0", fontSize: 13 }}><Link href="/data-dictionary">Open the Data Dictionary</Link></p>
  </section>;
}
