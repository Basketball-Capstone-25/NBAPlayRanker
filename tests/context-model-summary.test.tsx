import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelSummaryView } from "../app/ui/recommendation/_components/ContextModelSummaryPanel";

const data = {
  chosen_model: "Gradient boosting, shot + game context",
  selection_rule: "lowest log loss on the validation season",
  train_seasons: ["2020-21", "2023-24"],
  validation_season: "2024-25",
  test_season: "2025-26",
  candidates: [
    { model: "Logistic regression, shot only", why: "Simple baseline", validation_log_loss: 0.6421, test_log_loss: 0.639, test_auc: 0.659 },
    { model: "Gradient boosting, shot + game context", why: "Interactions", validation_log_loss: 0.6397, test_log_loss: 0.6362, test_auc: 0.663 },
  ],
  feature_importance: [
    { feature: "DIST", label: "Shot distance", group: "shot" as const, log_loss_rise: 0.06, share: 0.9 },
    { feature: "CLOCK_SEC", label: "Seconds left in the period", group: "game context" as const, log_loss_rise: 0.002, share: 0.1 },
  ],
  correlation: [{ feature: "DIST", label: "Shot distance", correlation: -0.229 }],
  make_rate_by_situation: [{ value: "Q1-Q3", make_rate: 0.472, shots: 1000 }],
  context_gain: { all: { mean: 0.0009, ci95: [0.0007, 0.0011] as [number, number], games: 1314 } },
};

describe("context model summary", () => {
  it("shows every candidate, the chosen model and the game-context share", () => {
    const html = renderToStaticMarkup(<ModelSummaryView data={data} />);
    expect(html).toContain("Logistic regression, shot only");
    expect(html).toContain('class="topPickRow"');
    expect(html).toContain("Game context is 10.0% of the total");
    expect(html).toContain("-0.229");
    expect(html).toContain("All shots 0.0009 [0.0007, 0.0011]");
  });
});
