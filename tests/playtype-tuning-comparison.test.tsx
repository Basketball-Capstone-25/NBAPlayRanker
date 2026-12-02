import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("../app/services/analytics", () => ({ fetchMlAnalysis: vi.fn() }));
import { TuningComparison } from "../app/ui/analytics/_components/StatisticalAnalysisPageClient";

const result = {
  cv: "GroupKFold by season",
  features_used: ["EFG_PCT"],
  ridge: { best_rmse: 0.058, best_params: { alpha: 1 } },
  random_forest: { best_rmse: 0.061, best_params: { n_estimators: 150, max_depth: null } },
  gradient_boosting: { best_rmse: 0.051, best_params: { learning_rate: 0.05 } },
};

describe("play-type tuning results", () => {
  it("ranks the settings tested by their measured RMSE and links to the separate season holdout", () => {
    const html = renderToStaticMarkup(<TuningComparison tuning={result} loading={false} />);
    expect(html).toContain("<strong>Gradient boosting</strong> recorded the lowest tuning error (0.0510 PPP)");
    expect(html).toContain("Maximum depth: unlimited");
    expect(html).toContain("Effective field goal %");
    expect(html).toContain('href="/model-metrics?dataset=synergy"');
    const alternate = { ...result, ridge: { ...result.ridge, best_rmse: 0.04 } };
    expect(renderToStaticMarkup(<TuningComparison tuning={alternate} loading={false} />))
      .toContain("<strong>Ridge regression</strong> recorded the lowest tuning error");
  });

  it("handles a backend response with too few seasons for tuning", () => {
    const unavailable = { ...result, ridge: null, random_forest: null, gradient_boosting: null };
    const html = renderToStaticMarkup(<TuningComparison tuning={unavailable} loading={false} />);
    expect(html).toContain("No tuning scores were returned");
    expect(html).not.toContain("<table");
    expect(html).not.toContain("0.0000 PPP");
  });
});
