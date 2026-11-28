// Service layer for recommendation-related API helpers.
export {
  API_BASE,
  authenticatedDownload,
  baselineRank,
  contextRank,
  fetchBaselineInfo,
  fetchMetaOptions,
  fetchPlaytypeViz,
  getBaselineCsvUrl,
  recommendationSeasonsOf,
  postJson,
  type MetaOptions,
  type BaselineRankResponse,
  type ContextRankResponse,
  type RankBy,
} from "../infrastructure/api-client";
