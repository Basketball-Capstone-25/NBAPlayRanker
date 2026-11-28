// Builds downloadable snapshots from the rows already displayed in the app.

export type ExportFormat = "csv" | "json" | "pdf";
export type ExportScalar = string | number | boolean | null;
export type ReportPayload = {
  report: "baseline_rankings" | "context_rankings" | "model_metrics";
  filters: Record<string, ExportScalar>;
  columns: string[];
  rows: Record<string, ExportScalar>[];
  metadata: Record<string, unknown>;
};

export const REPORT_EXPORT_PATH = "/api/exports/report";

/** Identify the filters that produced the displayed rows before enabling a download. */
export function resultKey(filters: Record<string, ExportScalar>): string {
  return JSON.stringify(filters);
}

const numberOrNull = (value: number | null | undefined): number | null => typeof value === "number" && Number.isFinite(value) ? value : null;

function capturedVersions(value: unknown): Record<string, string> | "Unavailable" {
  if (!value || typeof value !== "object" || Array.isArray(value)) return "Unavailable";
  const entries = Object.entries(value);
  if (!entries.length || !entries.every(([key, version]) => /^[a-z][a-z0-9_]{0,63}$/.test(key)
    && typeof version === "string" && /^(sha256:[a-f0-9]{64}|unavailable)$/.test(version))) return "Unavailable";
  return Object.fromEntries(entries);
}

/** Name the ranking order recorded in the filters; predicted PPP unless edge was chosen. */
function rankedByText(filters: ReportPayload["filters"]): string {
  return filters.rank_by === "edge" ? "edge over the league average" : "predicted PPP";
}

/** Copy the ranked rows, matchup filters and available dataset versions into the Baseline export. */
export function baselineReport(
  filters: ReportPayload["filters"],
  rows: { playType: string; pppPred: number | null; edge?: number | null; leagueRef?: number | null; pppOff: number | null; pppDef: number | null; pppGap: number | null; raw?: Record<string, unknown> }[],
): ReportPayload {
  return {
    report: "baseline_rankings", filters: { ...filters },
    columns: ["Play type", "Predicted PPP", "League average PPP", "Edge", "Our PPP", "Opponent PPP", "PPP gap"],
    rows: rows.map(row => ({
      "Play type": row.playType, "Predicted PPP": numberOrNull(row.pppPred),
      "League average PPP": numberOrNull(row.leagueRef), "Edge": numberOrNull(row.edge),
      "Our PPP": numberOrNull(row.pppOff), "Opponent PPP": numberOrNull(row.pppDef),
      "PPP gap": numberOrNull(row.pppGap),
    })),
    metadata: { title: "Matchup rankings", source: "displayed result snapshot",
      dataset_versions: capturedVersions(rows[0]?.raw?.dataset_versions),
      limitations: `Rows are ranked by ${rankedByText(filters)}. These are modeled rankings, not observed outcomes.` },
  };
}

/** Keep the baseline, model and situation-adjusted scores together so the exported ranking can be traced. */
export function contextReport(
  filters: ReportPayload["filters"],
  rows: { playType: string; finalPPP_display: number; edge_display?: number; leagueRef?: number; mlPPP: number; baselinePPP: number;
    deltaPPP_display: number; contextMult?: number; raw?: Record<string, unknown> }[],
): ReportPayload {
  return {
    report: "context_rankings", filters: { ...filters },
    columns: ["Play type", "Final PPP", "League average PPP", "Edge", "Stage 1 ML PPP", "Situation multiplier", "Baseline PPP", "Change in PPP"],
    rows: rows.map(row => ({
      "Play type": row.playType, "Final PPP": numberOrNull(row.finalPPP_display),
      "League average PPP": numberOrNull(row.leagueRef), "Edge": numberOrNull(row.edge_display),
      "Stage 1 ML PPP": numberOrNull(row.mlPPP), "Situation multiplier": numberOrNull(row.contextMult),
      "Baseline PPP": numberOrNull(row.baselinePPP), "Change in PPP": numberOrNull(row.deltaPPP_display),
    })),
    metadata: { title: "Context rankings", source: "displayed result snapshot",
      dataset_versions: capturedVersions(rows[0]?.raw?.dataset_versions),
      limitations: "Final PPP = Stage 1 ML PPP x the Stage 2 situation multiplier from the shot model. Rows are ranked by " + rankedByText(filters) + ". These are modeled rankings, not observed outcomes." },
  };
}

/** Export the displayed holdout metrics and split count along with their retrospective scope. */
export function metricsReport(data: {
  dataset_versions?: Record<string, string>;
  n_splits: number;
  metrics: { model: string; RMSE_mean: number; RMSE_std: number; MAE_mean: number; MAE_std: number; R2_mean: number; R2_std: number }[];
  rf_vs_baseline_t: number | null;
  rf_vs_baseline_p: number | null;
}): ReportPayload {
  return {
    report: "model_metrics", filters: { n_splits: data.n_splits },
    columns: ["Model", "RMSE mean", "RMSE SD", "MAE mean", "MAE SD", "R2 mean", "R2 SD"],
    rows: data.metrics.map(row => ({
      Model: row.model, "RMSE mean": numberOrNull(row.RMSE_mean), "RMSE SD": numberOrNull(row.RMSE_std),
      "MAE mean": numberOrNull(row.MAE_mean), "MAE SD": numberOrNull(row.MAE_std),
      "R2 mean": numberOrNull(row.R2_mean), "R2 SD": numberOrNull(row.R2_std),
    })),
    metadata: { title: "Holdout model metrics", source: "displayed result snapshot",
      dataset_versions: capturedVersions(data.dataset_versions),
      rf_vs_baseline_t: data.rf_vs_baseline_t, rf_vs_baseline_p: data.rf_vs_baseline_p,
      limitations: "Retrospective holdout evaluation; this table does not establish pre-game forecast accuracy." },
  };
}

/** Check the real response before starting a native HTTP attachment download. */
export async function prepareReportExport(payload: ReportPayload, format: ExportFormat, signal?: AbortSignal): Promise<string> {
  const body = JSON.stringify({ format, payload });
  const response = await fetch(REPORT_EXPORT_PATH, {
    method: "POST", credentials: "same-origin", cache: "no-store",
    headers: { "Content-Type": "application/json" }, body, signal,
  });
  const result = await response.json().catch(() => null);
  if (!response.ok || result?.ready !== true) {
    throw new Error(typeof result?.error === "string" ? result.error : "Could not prepare this export. Please try again.");
  }
  return body;
}

/** Submit the prepared body as a form so the browser handles the attachment download. */
export function submitReportExport(body: string): void {
  const form = document.createElement("form");
  const field = document.createElement("input");
  form.method = "POST";
  form.action = REPORT_EXPORT_PATH;
  form.target = "_blank";
  form.rel = "noopener";
  form.hidden = true;
  field.type = "hidden";
  field.name = "request";
  field.value = body;
  form.appendChild(field);
  document.body.appendChild(form);
  try { form.submit(); } finally { form.remove(); }
}
