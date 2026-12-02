import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ModelMetricsResponse } from "../app/services/analytics";
import { HoldoutResults } from "../app/ui/analytics/_components/ModelMetricsPageClient";

vi.mock("../app/services/analytics", () => ({ fetchModelMetrics: vi.fn() }));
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
  it("labels the lowest returned error and links to the separate tuning experiment", () => {
    const html = renderToStaticMarkup(<HoldoutResults data={report([["Ridge", 0.06], ["GradientBoosting", 0.04]])} />);
    expect(html).toMatch(/Lowest holdout error<\/h2><p[^>]*>Gradient Boosting<\/p>/);
    expect(html).toContain("0.0400");
    expect(html).toContain("4 season folds");
    expect(html).toContain("/statistical-analysis?dataset=synergy&amp;view=tuning");
    expect(html).toContain("Full holdout table and export");
    expect(html).not.toContain("p-value</dt><dd>&lt;0.0001");
  });

  it("credits both models when errors tie and leaves missing scores unranked", () => {
    const html = renderToStaticMarkup(<HoldoutResults data={report([["RandomForest", NaN], ["Ridge", 0.04], ["GradientBoosting", 0.04]])} />);
    expect(html).toMatch(/Joint lowest holdout error<\/h2><p[^>]*>Ridge · Gradient Boosting<\/p>/);
    expect(html).not.toContain("NaN");
    expect(html).not.toContain("0.0000");
  });

  it("shows an empty result instead of a winner when the report has no rows", () => {
    const html = renderToStaticMarkup(<HoldoutResults data={report([])} />);
    expect(html).toContain("No models returned scores");
    expect(html).not.toContain("Lowest holdout error");
  });
});
