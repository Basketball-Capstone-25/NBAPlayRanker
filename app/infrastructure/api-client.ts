import { normalizeShotAnalysis, type ShotAnalysis } from "../domain/shot-analysis";
/** API client: all fetch helpers for the FastAPI backend. */

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

// Small fetch helpers
//
// We keep these tiny and predictable.
// - fetchJson(): strict (throws on any non-2xx), good for stable Dataset1 endpoints.
// - fetchJsonWithStatus(): throws an ApiError that includes HTTP status so we can fallback
//   (super useful for Dataset2 because routes might be mounted under /pbp or at root).

import { createClient } from "../../lib/supabase/client";
import { localExportUrl } from "./export-contract";
import { parseDataQualityReport, type DataQualityReport } from "./data-quality";
import { parseDatasetCatalog, type DatasetMetadata, type DictionaryColumn } from "./dataset-catalog";
import { baselineNumber } from "../domain/baseline-metrics";
import type { CoachingConditions } from "../domain/gameplan-context";

/** Get Authorization headers for the current Supabase session. */
async function getAuthHeaders(): Promise<Record<string, string>> {
  try {
    const supabase = createClient();
    const { data } = await supabase.auth.getSession();
    const token = data.session?.access_token;
    if (token) {
      return { Authorization: `Bearer ${token}` };
    }
  } catch {
    // Supabase not configured — continue without auth
  }
  return {};
}

export const SERVER_UNREACHABLE = "Could not reach the NBA Play Ranker server. Check your connection and try again.";

/** fetch(), but a network failure reads as a plain sentence instead of "Failed to fetch". */
async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    // Still a TypeError, so callers with their own connection message keep it.
    throw new TypeError(SERVER_UNREACHABLE);
  }
}

async function fetchJson<T>(url: string): Promise<T> {
  const headers = await getAuthHeaders();
  const res = await apiFetch(url, { cache: "no-store", headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error ${res.status}: ${text}`);
  }
  const body = await res.json();
  if (body && typeof body === "object" && !Array.isArray(body)) {
    body.dataset_version = res.headers.get("X-Dataset-Version") || body.dataset_version;
    const versions = res.headers.get("X-Dataset-Versions");
    if (versions) body.dataset_versions = JSON.parse(versions);
  }
  return body as T;
}

/** POST a JSON body with the user's session token and return the parsed reply. */
export async function postJson<T>(url: string, body: unknown): Promise<T> {
  const authHeaders = await getAuthHeaders();
  const res = await apiFetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders },
    body: JSON.stringify(body ?? {}),
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}${text ? ` — ${text}` : ""}`);
  }
  return (await res.json()) as T;
}

class ApiError extends Error {
  status: number;
  url: string;
  body: string;

  constructor(status: number, url: string, body: string) {
    super(`API error ${status}: ${body}`);
    this.status = status;
    this.url = url;
    this.body = body;
  }
}

async function fetchJsonWithStatus<T>(url: string, signal?: AbortSignal): Promise<T> {
  const headers = await getAuthHeaders();
  const res = await apiFetch(url, { cache: "no-store", headers, ...(signal ? { signal } : {}) });
  const text = await res.text();

  if (!res.ok) {
    throw new ApiError(res.status, url, text);
  }

  try {
    return JSON.parse(text) as T;
  } catch {
    // If backend accidentally returned non-JSON, surface it clearly.
    throw new ApiError(res.status, url, text);
  }
}

/** Fetch the Synergy data-quality report, with plain messages for sign-in, role and connection problems. */
export async function fetchDataQualityReport(signal?: AbortSignal): Promise<DataQualityReport> {
  try {
    return parseDataQualityReport(await fetchJsonWithStatus<unknown>(`${API_BASE}/data/quality-report`, signal));
  } catch (error) {
    if (error instanceof ApiError) {
      if (error.status === 401) throw new Error("Sign in again to check data quality.");
      if (error.status === 403) throw new Error("An analyst account is required to view data checks.");
      if (error.status === 404) throw new Error("The data-check service is not available yet.");
      throw new Error("The data-check service is unavailable. Please try again.");
    }
    if (error instanceof TypeError) throw new Error("Could not reach the data-check service. Please try again.");
    throw error;
  }
}

/** List each bundled dataset with its version, pull date, seasons and row count. */
export async function fetchDatasetCatalog(signal?: AbortSignal): Promise<DatasetMetadata[]> {
  return parseDatasetCatalog(await fetchJsonWithStatus<unknown>(`${API_BASE}/meta/datasets`, signal));
}

/** Fetch the column definitions shown on the Data Dictionary page. */
export async function fetchDataDictionary(signal?: AbortSignal): Promise<{ columns: DictionaryColumn[] }> {
  const data = await fetchJsonWithStatus<{ columns: DictionaryColumn[] }>(`${API_BASE}/meta/data-dictionary`, signal);
  if (!Array.isArray(data?.columns)) throw new Error("Data Dictionary unavailable.");
  return data;
}

/**
 * Authenticated file download (PDF, CSV, etc.).
 * Uses a same-origin HTTP attachment. The server forwards the session token.
 */
export async function authenticatedDownload(url: string, filename?: string): Promise<void> {
  const downloadUrl = localExportUrl(url, API_BASE, filename);
  const headers = await getAuthHeaders();
  if (!headers.Authorization) throw new Error("Sign in to download this file.");
  const a = document.createElement("a");
  try {
    a.href = downloadUrl;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    // Do not force a download attribute: server errors must remain error pages.
    document.body.appendChild(a);
    a.click();
  } finally {
    a.remove();
  }
}

/** Try a list of candidate URLs in order and return the first one that works. */
async function tryJsonCandidates<T>(
  urls: string[],
  opts?: {
    // If true, we'll keep trying after 400/422 (useful when param names differ).
    // If false, we'll stop on non-404 errors.
    keepTryingOnClientError?: boolean;
  }
): Promise<{ data: T; usedUrl: string }> {
  let lastErr: unknown = null;

  for (const url of urls) {
    try {
      const data = await fetchJsonWithStatus<T>(url);
      return { data, usedUrl: url };
    } catch (e: any) {
      lastErr = e;

      // 404 => endpoint doesn't exist at this path; try the next candidate.
      if (e?.status === 404) continue;

      // Some endpoints exist but have different query param names, which can cause 422.
      // If keepTryingOnClientError is enabled, continue trying alternates.
      if (opts?.keepTryingOnClientError && (e?.status === 400 || e?.status === 422)) {
        continue;
      }

      // Otherwise stop early to avoid hiding real server errors (500, etc.)
      break;
    }
  }

  const attempted = urls.map((u) => `- ${u}`).join("\n");
  const msg = (lastErr as any)?.message ?? "Unknown error";
  throw new Error(`Request failed.\nTried:\n${attempted}\n\nLast error: ${msg}`);
}

// Types (Dataset1)

export type MetaOptions = {
  seasons: string[];
  /** SCRUM-986: completed seasons the recommenders may use; the season in progress is for accuracy checks only. */
  recommendationSeasons?: string[];
  inProgressSeason?: string | null;
  teams: string[];
  teamNames?: Record<string, string>;
  playTypes?: string[];
  sides?: string[];
  hasMlPredictions?: boolean;
  _fallback?: boolean;
};

export type TeamPlaytypesPreviewResponse = {
  season: string;
  total_rows: number;
  returned_rows: number;
  rows: Record<string, any>[];
};

export type BaselineRankResponse = {
  court_map_play_types?: string[];
  dataset_versions?: Record<string, string>;
  dataset_version?: string;
  season: string;
  our_team: string;
  opp_team: string;
  k: number;
  w_off: number;
  w_def: number;
  rankings: Record<string, any>[];
};

export type ContextRankResponse = {
  dataset_versions?: Record<string, string>;
  dataset_version?: string;
  season: string;
  our_team: string;
  opp_team: string;
  k: number;
  margin: number;
  period: number;
  time_remaining_period_sec: number;
  w_off: number;
  w_def: number;
  rankings: Record<string, any>[];
};

export type ModelMetricsResponse = {
  dataset_versions?: Record<string, string>;
  dataset_version?: string;
  n_splits: number;
  metrics: Array<{
    model: string;
    RMSE_mean: number;
    RMSE_std: number;
    MAE_mean: number;
    MAE_std: number;
    R2_mean: number;
    R2_std: number;
  }>;
  rf_vs_baseline_t: number | null;
  rf_vs_baseline_p: number | null;
};

// Statistical analysis response (what /analysis/ml returns)
export type MlAnalysisResponse = {
  dataset: any;
  eda: any;
  correlations: { labels: string[]; matrix: number[][] };
  target_feature_corr: Array<{ feature: string; corr: number; abs: number }>;
  feature_selection: any;
  model_selection?: any;
};

// Types (Dataset2 / Shots Intelligence + Viz)

// Shot Plan ranking response (Baseline shot recommender on Dataset2)
export type ShotPlanRankResponse = {
  season: string;
  our_team: string;
  opp_team: string;
  k: number;
  w_off: number;
  w_def: number;

  best_shooter?: any;
  top_shot_types: Record<string, any>[];
  top_zones: Record<string, any>[];
  top_pairs?: Record<string, any>[];

  metadata?: any;
  notes?: string[];

  // Optional debug: which endpoint actually served this response.
  _endpoint_used?: string;
};

// Current PBP heatmap contract, including the submitted filters and sample counts.
export type ShotHeatmapResponse = {
  image_base64: string;
  dataset_version?: string;
  caption?: string;
  season?: string;
  team?: string;
  opp?: string;
  shot_type?: string | null;
  zone?: string | null;
  max_shots?: number;
  n_shots?: number;
  n_shots_total?: number;
  n_shots_rendered?: number;
  n_shots_excluded_location?: number;
  n_shots_outside_halfcourt?: number;
  n_shots_omitted_by_cap?: number;

  // Optional debug: which endpoint actually served this response.
  _endpoint_used?: string;
};

export type ShotModelMetricsResponse = {
  source_sha256?: string;
  best_model?: string;
  later_season?: import("../domain/shot-analysis").ShotLaterSeason;
  n_splits: number;
  metrics: Array<{
    model: string;
    RMSE_mean: number;
    RMSE_std: number;
    MAE_mean: number;
    MAE_std: number;
    R2_mean: number;
    R2_std: number;
  }>;
};

export type ShotMlAnalysisResponse = ShotAnalysis;

// Dataset2: PBP meta options for dropdowns
export type PbpMetaOptions = {
  seasons: string[];
  teams: string[];
  shotTypes?: string[];
  zones?: string[];
};

// Dataset2: PBP shots preview response for Shots Explorer page
export type PbpShotsPreviewResponse = {
  season: string;
  team: string;
  opp?: string | null;
  shot_type?: string | null;
  zone?: string | null;
  total_rows: number;
  returned_rows: number;
  columns: string[];
  rows: Record<string, any>[];

  // Optional debug: which endpoint actually served this response.
  _endpoint_used?: string;
};

// Helpers to keep UI from crashing
//
// You hit a runtime error like:
//   data.feature_selection.correlation_filter.threshold is undefined
//
// That’s a *shape mismatch* issue. The cleanest fix is to normalize the response
// here so pages can safely read expected fields without tons of optional chaining.

function normalizeFeatureSelection(fs: any): any {
  const out = fs && typeof fs === "object" ? { ...fs } : {};

  const cfRaw = out.correlation_filter && typeof out.correlation_filter === "object"
    ? out.correlation_filter
    : {};

  out.correlation_filter = {
    ...cfRaw,
    threshold: cfRaw.threshold ?? null,
    kept: Array.isArray(cfRaw.kept) ? cfRaw.kept : [],
    dropped: Array.isArray(cfRaw.dropped) ? cfRaw.dropped : Array.isArray(cfRaw.removed) ? cfRaw.removed : [],
  };

  // You can extend normalization here if pages rely on other keys.
  return out;
}

function normalizeAnalysisResponse<T extends { feature_selection?: any }>(raw: any): T {
  const obj = raw && typeof raw === "object" ? { ...raw } : {};
  obj.feature_selection = normalizeFeatureSelection(obj.feature_selection);
  return obj as T;
}

// Meta (Dataset1)

/** Seasons offered by Baseline, Context ML and Gameplan: completed seasons only. */
export function recommendationSeasonsOf(meta: Pick<MetaOptions, "seasons" | "recommendationSeasons">): string[] {
  return meta.recommendationSeasons ?? meta.seasons ?? [];
}

/** Load the seasons, teams and play types that exist in the data. Offers no choices if the backend is down. */
export async function fetchMetaOptions(): Promise<MetaOptions> {
  try {
    return await fetchJson<MetaOptions>(`${API_BASE}/meta/options`);
  } catch {
    // If the backend isn't running, offer no choices rather than a made-up list.
    return {
      seasons: [],
      teams: [],
      teamNames: {},
      playTypes: [],
      sides: ["offense", "defense"],
      hasMlPredictions: false,
      _fallback: true,
    };
  }
}

// Dataset2 (PBP) Meta
//
// We keep Dataset2 dropdowns separate from Dataset1 meta, because Dataset2 has
// its own set of seasons/teams coming from the PBP shots parquet.
//
// Backend exposes:
//   GET /pbp/meta/options
// returning:
//   { seasons: [...], teams: [...], shotTypes: [...], zones: [...] }
//
// Defensive behavior:
// - If /pbp isn't mounted, we fall back to Dataset1 meta so UI doesn't crash.

/** Load the shot dataset's own seasons, teams, shot types and zones. */
export async function fetchPbpMetaOptions(options: { strict?: boolean } = {}): Promise<PbpMetaOptions> {
  try {
    return await fetchJson<PbpMetaOptions>(`${API_BASE}/pbp/meta/options`);
  } catch (error) {
    // After a reload, fallback options cannot establish which filters still exist.
    if (options.strict) throw error;
    const m = await fetchMetaOptions();
    return {
      seasons: m.seasons ?? [],
      teams: m.teams ?? [],
      shotTypes: [],
      zones: [],
    };
  }
}

/** Describe how the play-type data was prepared (shown under Data Explorer details). */
export async function fetchPipelineInfo(): Promise<any> {
  return await fetchJson(`${API_BASE}/meta/pipeline`);
}

/** Fetch the baseline formula and its default offense/defense weights. */
export async function fetchBaselineInfo(): Promise<any> {
  return await fetchJson(`${API_BASE}/meta/baseline-formula`);
}

// Data Explorer (Dataset1)

/** Fetch team play-type rows for the Data Explorer table. */
export async function fetchTeamPlaytypesPreview(opts: {
  season: string;
  team?: string;
  side?: string;
  playType?: string;
  minPoss?: number;
  limit?: number;
}): Promise<TeamPlaytypesPreviewResponse> {
  const { season, team, side, playType, minPoss = 0, limit = 200 } = opts;

  const params = new URLSearchParams();
  params.set("season", season);
  if (team) params.set("team", team);
  if (side) params.set("side", side);
  if (playType) params.set("play_type", playType);
  params.set("min_poss", String(minPoss));
  params.set("limit", String(limit));

  return await fetchJson<TeamPlaytypesPreviewResponse>(
    `${API_BASE}/data/team-playtypes?${params.toString()}`
  );
}

/** Build the CSV export URL for the same filters as the Data Explorer table. */
export function getTeamPlaytypesCsvUrl(opts: {
  season: string;
  team?: string;
  side?: string;
  playType?: string;
  minPoss?: number;
  limit?: number; //
}): string {
  const { season, team, side, playType, minPoss = 0 } = opts;

  const params = new URLSearchParams();
  params.set("season", season);
  if (team) params.set("team", team);
  if (side) params.set("side", side);
  if (playType) params.set("play_type", playType);
  params.set("min_poss", String(minPoss));

  return `${API_BASE}/data/team-playtypes.csv?${params.toString()}`;
}

// Baseline ranking (Dataset1)

/** Order for ranked play types: predicted PPP (default) or edge over the league average. */
export type RankBy = "ppp" | "edge";

/** Rank play types for a matchup with the baseline formula (no game context). */
export async function baselineRank(opts: {
  season: string;
  our: string;
  opp: string;
  k?: number;
  wOff?: number;
  wDef?: number;
  rankBy?: RankBy;
}): Promise<
  Array<{
    playType: string;
    courtMapAvailable?: boolean;
    pppPred: number | null;
    /** The ML play-type prediction for the same matchup, for comparison. */
    pppMl: number | null;
    edge: number | null;
    leagueRef: number | null;
    pppOff: number | null;
    pppDef: number | null;
    pppGap: number | null;
    rationale: string;
    raw: Record<string, any>;
  }>
> {
  // ✅ FIX: destructure wDef so it exists (and give it a safe default)
  const { season, our, opp, k = 5, wOff = 0.5, wDef = 0.5, rankBy = "ppp" } = opts;

  const params = new URLSearchParams({
    season,
    our,
    opp,
    k: String(k),
    w_off: String(wOff),
    w_def: String(wDef),
    rank_by: rankBy,
  });

  const data = await fetchJson<BaselineRankResponse>(
    `${API_BASE}/rank-plays/baseline?${params.toString()}`
  );

  const rankings = Array.isArray(data.rankings) ? data.rankings : [];

  const rows = rankings.map((r) => ({
    playType: r.PLAY_TYPE,
    courtMapAvailable: data.court_map_play_types?.includes(r.PLAY_TYPE),
    pppPred: baselineNumber(r.PPP_PRED),
    pppMl: baselineNumber(r.PPP_ML),
    edge: baselineNumber(r.EDGE),
    leagueRef: baselineNumber(r.PPP_LEAGUE_REF),
    pppOff: baselineNumber(r.PPP_OFF_SHRUNK),
    pppDef: baselineNumber(r.PPP_DEF_SHRUNK),
    pppGap: baselineNumber(r.PPP_GAP),
    rationale: r.RATIONALE || "",
    raw: { ...r, dataset_versions: data.dataset_versions },
  }));
  // Keep the API's order for scored plays, then list any unranked plays.
  return [...rows.filter(row => row.pppPred !== null), ...rows.filter(row => row.pppPred === null)];
}

/** Build the CSV export URL for a baseline ranking. */
export function getBaselineCsvUrl(opts: {
  season: string;
  our: string;
  opp: string;
  k?: number;
  wOff?: number;
  wDef?: number;
  rankBy?: RankBy;
}): string {
  const { season, our, opp, k = 5, wOff = 0.5, rankBy = "ppp" } = opts;

  const params = new URLSearchParams({
    season,
    our,
    opp,
    k: String(k),
    w_off: String(wOff),
    w_def: String(opts.wDef ?? 0.5),
    rank_by: rankBy,
  });

  return `${API_BASE}/rank-plays/baseline.csv?${params.toString()}`;
}

// Context + ML ranking (Dataset1)

/** Rank play types for a matchup and game situation with the context ML model. */
export async function contextRank(opts: {
  season: string;
  our: string;
  opp: string;
  margin: number;
  period: number;
  timeRemaining: number; // seconds remaining in current period
  k?: number;
  wOff?: number;
  coaching?: CoachingConditions;
  rankBy?: RankBy;
}): Promise<
  Array<{
    playType: string;
    finalPPP: number;
    edge: number;
    leagueRef: number;
    mlPPP: number;
    baselinePPP: number;
    deltaPPP: number;
    contextLabel: string;
    rationale: string;
    shotZone: string;
    contextMult: number;
    contextModelled: boolean;
    threesPerPoss: number | null;
    conditionsApplied: string;
    conditionsNoted: string;
    shotOptions: ShotOption[];
    raw: Record<string, any>;
  }>
> {
  const {
    season,
    our,
    opp,
    margin,
    period,
    timeRemaining,
    k = 5,
    wOff = 0.5,
  } = opts;

  const params = new URLSearchParams({
    season,
    our,
    opp,
    margin: String(margin),
    period: String(period),
    time_remaining: String(timeRemaining),
    k: String(k),
    w_off: String(wOff),
    rank_by: opts.rankBy ?? "ppp",
  });

  if (opts.coaching) params.set("coaching", JSON.stringify(opts.coaching));

  const data = await fetchJson<ContextRankResponse>(
    `${API_BASE}/rank-plays/context-ml?${params.toString()}`
  );

  const rows = Array.isArray(data.rankings) ? data.rankings : [];

  return rows.map((r) => ({
    playType: r.PLAY_TYPE,
    finalPPP: Number(r.PPP_CONTEXT),
    edge: Number(r.EDGE),
    leagueRef: Number(r.PPP_LEAGUE_REF),
    mlPPP: Number(r.PPP_ML_BLEND),
    baselinePPP: Number(r.PPP_BASELINE),
    deltaPPP: Number(r.DELTA_VS_BASELINE),
    contextLabel: r.CONTEXT_LABEL || "",
    rationale: r.RATIONALE || "",
    shotZone: typeof r.SHOT_ZONE === "string" ? r.SHOT_ZONE : "",
    // SCRUM-988: Stage 2 of the stacked model.
    contextMult: Number(r.CONTEXT_MULT ?? 1),
    contextModelled: r.CONTEXT_MODELLED !== false,
    threesPerPoss: r.THREES_PER_POSS == null ? null : Number(r.THREES_PER_POSS),
    conditionsApplied: typeof r.CONDITIONS_APPLIED === "string" ? r.CONDITIONS_APPLIED : "",
    conditionsNoted: typeof r.CONDITIONS_NOTED === "string" ? r.CONDITIONS_NOTED : "",
    // SCRUM-991: the shots Stage 2 expects to pay off most for this play in this situation.
    shotOptions: Array.isArray(r.SHOT_OPTIONS) ? (r.SHOT_OPTIONS as ShotOption[]) : [],
    raw: { ...r, dataset_versions: data.dataset_versions },
  }));
}

/** A shot a play type can end in, scored by the shot model for the chosen situation (SCRUM-991). */
export type ShotOption = {
  shot_type: string;
  points: number;
  /** Share of the play type's shots that are this shot. */
  share: number;
  /** League-wide make probability for this shot in the situation. */
  make_prob: number;
  /** make_prob x points. */
  expected_points: number;
  /** Change in expected points vs the situations this shot is usually taken in. */
  change_vs_usual: number;
};

export type ContextModelSummary = {
  chosen_model: string;
  selection_rule: string;
  train_seasons: string[];
  validation_season: string;
  test_season: string;
  candidates: { model: string; why: string; validation_log_loss: number; test_log_loss: number; test_auc: number }[];
  feature_importance: { feature: string; label: string; group: "shot" | "game context"; log_loss_rise: number; share: number }[];
  correlation: { feature: string; label: string; correlation: number }[];
  make_rate_by_situation: { value: string; make_rate: number; shots: number }[];
  context_gain: Record<string, { mean: number; ci95: [number, number]; games: number } | undefined>;
};

/** What the Context ML shot model is and what drives it (SCRUM-991). */
export async function fetchContextModelSummary(signal?: AbortSignal): Promise<ContextModelSummary> {
  return await fetchJsonWithStatus<ContextModelSummary>(`${API_BASE}/meta/context-model`, signal);
}

// Model metrics (Dataset1)

/** Fetch season-holdout errors for the baseline and ML models. */
export async function fetchModelMetrics(nSplits = 5): Promise<ModelMetricsResponse> {
  const params = new URLSearchParams({ n_splits: String(nSplits) });
  return await fetchJson<ModelMetricsResponse>(
    `${API_BASE}/metrics/baseline-vs-ml?${params.toString()}`
  );
}

// Context ML Stage 2 shot model holdout metrics (SCRUM-988)

export type ShotModelScores = { shots: number; log_loss: number; brier: number; auc: number | null };
export type ContextGain = { mean: number; ci95: [number, number]; games: number; rounds: number };
export type ContextModelSubset = {
  "overall make rate (no model)": ShotModelScores;
  "shot only (no game context)": ShotModelScores;
  "shot + game context (Stage 2)": ShotModelScores;
  log_loss_gain_from_context?: ContextGain;
};
export type ContextModelEvaluation = {
  season: string;
  subsets: Record<string, ContextModelSubset>;
  calibration: { bin: string; predicted: number; observed: number; shots: number }[];
  points_per_shot_by_situation: { situation: string; shots: number; observed: number; predicted: number }[];
};
export type ContextModelMetrics = {
  model: string;
  target: string;
  features: string[];
  train_seasons: string[];
  test_season: string;
  source_sha256?: string;
  holdout: ContextModelEvaluation;
  season_in_progress?: ContextModelEvaluation;
  lookup_table_trained_on?: string[];
};

/** Read the saved holdout metrics of the Context ML shot model. */
export async function fetchContextModelMetrics(signal?: AbortSignal): Promise<ContextModelMetrics> {
  return await fetchJsonWithStatus<ContextModelMetrics>(`${API_BASE}/metrics/context-model`, signal);
}

// Statistical Analysis (Dataset1)

/** Fetch the saved statistical analysis of the play-type models. */
export async function fetchMlAnalysis(opts?: {
  nSplits?: number;
  minPoss?: number;
  refresh?: boolean;
  featuresOnly?: boolean;
}): Promise<MlAnalysisResponse> {
  const nSplits = opts?.nSplits ?? 5;
  const minPoss = opts?.minPoss ?? 25;

  const params = new URLSearchParams();
  params.set("n_splits", String(nSplits));
  params.set("min_poss", String(minPoss));
  if (opts?.featuresOnly) params.set("features_only", "true");
  if (opts?.refresh) params.set("refresh", "true");

  const raw = await fetchJson<MlAnalysisResponse>(
    `${API_BASE}/analysis/ml?${params.toString()}`
  );

  // Normalize so pages can read expected fields safely.
  return normalizeAnalysisResponse<MlAnalysisResponse>(raw);
}

// SportyPy Visualization (Dataset1)

/** Fetch the court diagram for the ranked play types. */
export async function fetchPlaytypeViz(opts: {
  season: string;
  our: string;
  opp: string;
  playType: string;
  wOff: number;
}) {
  const params = new URLSearchParams({
    season: opts.season,
    our: opts.our,
    opp: opts.opp,
    play_type: opts.playType,
    w_off: String(opts.wOff),
  });

  return await fetchJson<{ caption: string; image_base64: string }>(
    `${API_BASE}/viz/playtype-zones?${params.toString()}`
  );
}

// Shot Intelligence (Dataset2)
//

//
// we implement defensive helpers that try the most likely candidate paths
// and also try alternate query param naming (our/opp vs our_team/opp_team).

/** Rank shot zones for a matchup on the Shot Plan page. */
export async function fetchShotPlanRank(opts: {
  season: string;
  our: string;
  opp: string;
  k?: number;
  wOff?: number;
}): Promise<ShotPlanRankResponse> {
  const { season, our, opp, k = 5, wOff = 0.5 } = opts;

  // Build multiple param variants (FastAPI ignores unknown params, so this is safe).
  const pA = new URLSearchParams({
    season,
    our,
    opp,
    k: String(k),
    w_off: String(wOff),
  });

  const pB = new URLSearchParams({
    season,
    our_team: our,
    opp_team: opp,
    k: String(k),
    w_off: String(wOff),
  });

  // Candidate URLs in priority order.
  const candidates = [
    // Preferred Dataset2 mount
    `${API_BASE}/pbp/shotplan/rank?${pA.toString()}`,
    `${API_BASE}/pbp/shotplan/rank?${pB.toString()}`,

    // Legacy / root mounts (some builds do this)
    `${API_BASE}/shotplan/rank?${pA.toString()}`,
    `${API_BASE}/shotplan/rank?${pB.toString()}`,
  ];

  const { data, usedUrl } = await tryJsonCandidates<ShotPlanRankResponse>(candidates, {
    keepTryingOnClientError: true, // helps if one variant 422s but another works
  });

  // Normalize fields so UI can rely on a consistent shape.
  const safe: ShotPlanRankResponse = {
    season: (data as any)?.season ?? season,
    our_team: (data as any)?.our_team ?? (data as any)?.our ?? our,
    opp_team: (data as any)?.opp_team ?? (data as any)?.opp ?? opp,
    k: (data as any)?.k ?? k,
    w_off: (data as any)?.w_off ?? (data as any)?.wOff ?? wOff,
    w_def: (data as any)?.w_def ?? (data as any)?.wDef ?? (1 - wOff),

    top_shot_types: Array.isArray((data as any)?.top_shot_types)
      ? (data as any).top_shot_types
      : [],
    top_zones: Array.isArray((data as any)?.top_zones)
      ? (data as any).top_zones
      : [],
    top_pairs: Array.isArray((data as any)?.top_pairs)
      ? (data as any).top_pairs
      : undefined,

    best_shooter: (data as any)?.best_shooter,
    metadata: (data as any)?.metadata,
    notes: Array.isArray((data as any)?.notes) ? (data as any).notes : undefined,
    _endpoint_used: usedUrl,
  };

  return safe;
}

export class NoMatchingShotsError extends Error {
  constructor() {
    super("No shots match these filters. Try a different matchup or clear the shot type and zone.");
  }
}

/** Render a shot-attempt heatmap image for a team and opponent. */
export async function fetchShotHeatmap(opts: {
  season: string;
  team?: string;
  our?: string;
  opp: string;
  shotType?: string;
  zone?: string;
  maxShots?: number;
}): Promise<ShotHeatmapResponse> {
  const team = opts.team ?? opts.our;
  if (!team) {
    throw new Error("fetchShotHeatmap requires either `team` or `our`.");
  }

  const pPbp = new URLSearchParams({
    season: opts.season,
    our: team,
    opp: opts.opp,
  });
  if (opts.shotType) pPbp.set("shot_type", opts.shotType);
  if (opts.zone) pPbp.set("zone", opts.zone);
  if (opts.maxShots != null) pPbp.set("max_shots", String(opts.maxShots));

  const usedUrl = `${API_BASE}/pbp/viz/shot-heatmap?${pPbp.toString()}`;
  let data: ShotHeatmapResponse;
  try {
    data = await fetchJsonWithStatus<ShotHeatmapResponse>(usedUrl);
  } catch (reason) {
    if (reason instanceof ApiError) {
      if (reason.status === 401) throw new Error("Sign in again to view shot heatmaps.");
      if (reason.status === 403) throw new Error("An analyst or coach account is required to view shot heatmaps.");
      if (reason.status === 404) {
        let detail;
        try {
          detail = JSON.parse(reason.body)?.detail;
        } catch {
          // A missing service can return an HTML 404 instead of matchup data.
        }
        if (detail?.message === "No shots matched these heatmap filters.") throw new NoMatchingShotsError();
      }
      if (reason.status === 400 || reason.status === 422) throw new Error("Check the season, teams and heatmap filters, then try again.");
      throw new Error("The heatmap service is unavailable. Please try again.");
    }
    if (reason instanceof TypeError) throw new Error("Could not reach the heatmap service. Please try again.");
    throw reason;
  }
  if (typeof data?.image_base64 !== "string" || !data.image_base64) throw new Error("The heatmap service did not return an image. Please try again.");
  return { ...data, _endpoint_used: usedUrl };
}

/** Build the Shot Plan PDF export URL. */
export function getShotPlanPdfUrl(opts: {
  season: string;
  our: string;
  opp: string;
  k?: number;
  wOff?: number;
  shotType?: string;
  zone?: string;
  maxShots?: number;
}): string {
  const { season, our, opp, k = 5, wOff = 0.7, shotType, zone, maxShots = 35000 } = opts;

  const params = new URLSearchParams({
    season,
    our,
    opp,
    k: String(k),
    w_off: String(wOff),
    max_shots: String(maxShots),
  });

  if (shotType) params.set("shot_type", shotType);
  if (zone) params.set("zone", zone);

  return `${API_BASE}/export/shotplan.pdf?${params.toString()}`;
}

/** Fetch the saved statistical analysis of the shot models. */
export async function fetchShotMlAnalysis(opts?: {
  nSplits?: number;
  refresh?: boolean;
}): Promise<ShotMlAnalysisResponse> {
  const nSplits = opts?.nSplits ?? 5;
  const params = new URLSearchParams();
  params.set("n_splits", String(nSplits));
  if (opts?.refresh) params.set("refresh", "true");

  const raw = await fetchJson<ShotMlAnalysisResponse>(
    `${API_BASE}/analysis/shot-ml?${params.toString()}`
  );

  // Normalize so pages can safely access correlation_filter.threshold, kept, etc.
  return normalizeShotAnalysis(raw);
}

/** Fetch grouped cross-validation results for the shot models. */
export async function fetchShotModelMetrics(
  nSplits = 5
): Promise<ShotModelMetricsResponse> {
  const params = new URLSearchParams({ n_splits: String(nSplits) });
  return await fetchJson<ShotModelMetricsResponse>(
    `${API_BASE}/metrics/shot-models?${params.toString()}`
  );
}

// Dataset2 Shots Explorer helpers (WHAT shot-explorer PAGE NEEDS)
//
//  backend currently 404s on:
//   GET /pbp/shots/preview
//
// That means either:
// - the endpoint isn't implemented, OR
// - it exists at a different mount path (often /shots/preview)
//
// We handle that here by trying both paths so the UI doesn't break.

function buildPbpShotsParams(opts: {
  season: string;
  team: string;
  opp?: string;
  shotType?: string;
  zone?: string;
  limit?: number;
}) {
  const params = new URLSearchParams();

  params.set("season", opts.season);
  params.set("limit", String(opts.limit ?? 50));

  // Team naming variants: some endpoints use team, some use our
  params.set("team", opts.team);
  params.set("our", opts.team);

  if (opts.opp) params.set("opp", opts.opp);

  // Shot type naming variants
  if (opts.shotType) {
    params.set("shot_type", opts.shotType);
    params.set("shotType", opts.shotType);
  }

  if (opts.zone) params.set("zone", opts.zone);

  return params;
}

/** Fetch one page of shots for the Data Explorer shot table. */
export async function fetchPbpShotsPreview(opts: {
  season: string;
  team: string;
  opp?: string;
  shotType?: string;
  zone?: string;
  limit?: number;
}): Promise<PbpShotsPreviewResponse> {
  const params = buildPbpShotsParams(opts);

  const candidates = [
    // Preferred Dataset2 mount
    `${API_BASE}/pbp/shots/preview?${params.toString()}`,

    // Fallback if backend mounted it at root
    `${API_BASE}/shots/preview?${params.toString()}`,
  ];

  const { data, usedUrl } = await tryJsonCandidates<PbpShotsPreviewResponse>(candidates, {
    keepTryingOnClientError: true,
  });

  // Normalize table-safe shape (so UI never crashes)
  const safe: PbpShotsPreviewResponse = {
    season: (data as any)?.season ?? opts.season,
    team: (data as any)?.team ?? (data as any)?.our ?? opts.team,
    opp: (data as any)?.opp ?? null,
    shot_type: (data as any)?.shot_type ?? null,
    zone: (data as any)?.zone ?? null,

    total_rows: Number((data as any)?.total_rows ?? 0),
    returned_rows: Number((data as any)?.returned_rows ?? (data as any)?.rows?.length ?? 0),

    columns: Array.isArray((data as any)?.columns) ? (data as any).columns : [],
    rows: Array.isArray((data as any)?.rows) ? (data as any).rows : [],

    _endpoint_used: usedUrl,
  };

  return safe;
}

/** Build the CSV export URL for the filtered shots. */
export function getPbpShotsCsvUrl(opts: {
  season: string;
  team: string;
  opp?: string;
  shotType?: string;
  zone?: string;
  limit?: number;
}): string {
  const params = buildPbpShotsParams({
    ...opts,
    limit: opts.limit ?? 5000, // exports usually larger than preview
  });

  // Prefer /pbp path
  return `${API_BASE}/pbp/shots.csv?${params.toString()}`;
}

/** Optional helper: if /pbp/shots.csv is not mounted in  backend, */
export function getPbpShotsCsvUrlLegacy(opts: {
  season: string;
  team: string;
  opp?: string;
  shotType?: string;
  zone?: string;
  limit?: number;
}): string {
  const params = buildPbpShotsParams({
    ...opts,
    limit: opts.limit ?? 5000,
  });

  return `${API_BASE}/shots.csv?${params.toString()}`;
}

// SCRUM-825: where a player made shots against the opponent (Context ML).
export type ShotPlayer = { id: string; name: string; made: number };
export type PlayerMadeShots = {
  player: { id: string; name: string };
  our: string;
  opp: string;
  seasons: string[];
  games: number;
  player_games: number;
  attempts: number;
  made: number;
  shown: number;
  excluded_location: number;
  outside_halfcourt: number;
  points: [number, number][];
};

/** Like fetchJsonWithStatus, but a refused request reads as the backend's own explanation. */
async function fetchExplained<T>(url: string, signal?: AbortSignal): Promise<T> {
  try {
    return await fetchJsonWithStatus<T>(url, signal);
  } catch (error) {
    if (error instanceof ApiError) {
      let message = `The request failed (${error.status}). Try again.`;
      try {
        const detail = JSON.parse(error.body)?.detail;
        if (typeof detail === "string" && detail.trim()) message = detail;
      } catch {
        // keep the generic message
      }
      throw new Error(message);
    }
    throw error;
  }
}

/** List seasons that have play-by-play shots, for the player heat map. */
export function fetchPlayerShotSeasons(signal?: AbortSignal): Promise<{ seasons: string[] }> {
  return fetchExplained(`${API_BASE}/viz/player-made-shots/seasons`, signal);
}

/** List a team's players with their made shots against an opponent. */
export function fetchShotPlayers(
  opts: { our: string; opp: string; seasons: string[] },
  signal?: AbortSignal,
): Promise<{ players: ShotPlayer[]; unnamed_players: number }> {
  const params = new URLSearchParams({ our: opts.our, opp: opts.opp, seasons: opts.seasons.join(",") });
  return fetchExplained(`${API_BASE}/viz/player-made-shots/players?${params}`, signal);
}

/** Fetch one player's made shots against an opponent for the chosen seasons. */
export function fetchPlayerMadeShots(
  opts: { our: string; opp: string; seasons: string[]; player: string },
  signal?: AbortSignal,
): Promise<PlayerMadeShots> {
  const params = new URLSearchParams({ our: opts.our, opp: opts.opp, seasons: opts.seasons.join(","), player: opts.player });
  return fetchExplained(`${API_BASE}/viz/player-made-shots?${params}`, signal);
}
