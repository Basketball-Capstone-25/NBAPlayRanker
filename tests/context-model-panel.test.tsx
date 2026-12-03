import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { EvaluationTables } from "../app/ui/analytics/_components/ContextModelPanel";

const scores = (log_loss: number) => ({ shots: 1000, log_loss, brier: 0.22, auc: 0.66 });
const evaluation = {
  season: "2025-26",
  subsets: {
    all: {
      "overall make rate (no model)": scores(0.691),
      "shot only (no game context)": scores(0.6368),
      "shot + game context (Stage 2)": scores(0.6359),
      log_loss_gain_from_context: { mean: 0.0009, ci95: [0.0007, 0.0011] as [number, number], games: 1314, rounds: 500 },
    },
  },
  calibration: [],
  points_per_shot_by_situation: [{ situation: "last 2 min, tied", shots: 376, observed: 0.894, predicted: 0.861 }],
};

describe("context model panel", () => {
  it("shows the three models, the gain from game context with its interval, and points per shot", () => {
    const html = renderToStaticMarkup(<EvaluationTables evaluation={evaluation} title="Holdout season 2025-26" />);
    expect(html).toContain("Shot + game context (Stage 2)");
    expect(html).toContain("All shots");
    expect(html).toContain("0.6359");
    expect(html).toContain("+0.0009 log loss");
    expect(html).toContain("95% interval +0.0007 to +0.0011");
    expect(html).toContain("1,314 games resampled");
    expect(html).toContain("last 2 min, tied");
    expect(html).toContain("0.861");
  });
});
