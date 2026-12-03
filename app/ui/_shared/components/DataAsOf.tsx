"use client";

// UI Layer — "Data as of" line in the shared footer, so every page shows how current the data is (SCRUM-847).
// The dates come from the loaded dataset files, so a data reload or redeploy updates them without code changes.

import { useEffect, useState } from "react";
import { fetchDatasetCatalog } from "../../../infrastructure/api-client";
import type { DatasetMetadata } from "../../../infrastructure/dataset-catalog";

const SHOWN = [["synergy", "play types"], ["shots", "shots"]] as const;

/** Plain-language data date for the play-type and shot data; a missing date is stated, not hidden. */
export function dataAsOfLabel(datasets: readonly DatasetMetadata[]): string {
  const parts = SHOWN.map(([id, label]) => {
    const d = datasets.find((x) => x.id === id);
    const date = d?.status !== "unavailable" ? d?.pulled_at?.slice(0, 10) : undefined;
    return `${label} ${date || "date not recorded"}`;
  });
  return `Data as of: ${parts.join(" · ")}`;
}

/** Fetches the dataset catalog once per page load; signed-out visitors see nothing. */
export default function DataAsOf() {
  const [label, setLabel] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    fetchDatasetCatalog(controller.signal)
      .then((datasets) => setLabel(dataAsOfLabel(datasets)))
      .catch((e: { status?: number }) => {
        if (controller.signal.aborted || e?.status === 401) return;
        setLabel("Data as of: date unavailable");
      });
    return () => controller.abort();
  }, []);
  return label ? <div>{label}</div> : null;
}
