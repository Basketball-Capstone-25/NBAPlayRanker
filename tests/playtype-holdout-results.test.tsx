import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ModelMetricsResponse } from "../app/services/analytics";
import { HoldoutResults } from "../app/ui/analytics/_components/ModelMetricsPageClient";

vi.mock("../app/services/analytics", () => ({ fetchModelMetrics: vi.fn() }));
vi.mock("../app/services/dataExplorer", () => ({ fetchMetaOptions: vi.fn(), fetchTeamPlaytypesPreview: vi.fn() }));
vi.mock("../lib/supabase/client", () => ({ createClient: vi.fn() }));

function report(scores: [string, number][]): ModelMetricsResponse {
  return {
    n_splits: 4, rf_vs_baseline_t: null, rf_vs_baseline_p: null,
    metrics: scores.map(([model, RMSE_mean]) => ({
      model, RMSE_mean, RMSE_std: 0.01, MAE_mean: 0.02, MAE_std: 0.01, R2_mean: 0.9, R2_std: 0.05,
    })),
  };
}

describe("play-type season holdout", () => {
  it("titles the chart by what it compares and shows the table and comparison open", () => {
    const html = renderToStaticMarkup(<HoldoutResults data={report([["Ridge", 0.06], ["GradientBoosting", 0.04], ["Baseline (league mean)", 0.08]])} />);
    expect(html).toContain("PPP Prediction RMSE");
    expect(html).not.toContain("Lowest holdout error");
    expect(html).toContain("0.0400");
    expect(html).toContain("4 season folds");
    expect(html).toContain("Model Metrics Table");
    expect(html).not.toContain("R²");
    expect(html).not.toContain("<details");
    expect(html).toContain("Compare models on a 100-possession scale (points)");
    expect(html).not.toContain("Swap");
    expect(html).not.toContain("p-value");
  });

  it("leaves missing scores unranked", () => {
    const html = renderToStaticMarkup(<HoldoutResults data={report([["RandomForest", NaN], ["Ridge", 0.04], ["GradientBoosting", 0.04]])} />);
    expect(html).not.toContain("NaN");
    expect(html).not.toContain("0.0000");
  });

  it("shows an empty result when the report has no rows", () => {
    const html = renderToStaticMarkup(<HoldoutResults data={report([])} />);
    expect(html).toContain("No models returned scores");
  });
});
