import { describe, expect, it } from "vitest";
import { recommendationSeasonsOf } from "../app/infrastructure/api-client";

describe("recommendation seasons (SCRUM-986)", () => {
  it("offers only completed seasons when the API lists them", () => {
    expect(recommendationSeasonsOf({ seasons: ["2025-26", "2026-27"], recommendationSeasons: ["2025-26"] }))
      .toEqual(["2025-26"]);
  });

  it("falls back to every loaded season for an older API", () => {
    expect(recommendationSeasonsOf({ seasons: ["2024-25", "2025-26"] })).toEqual(["2024-25", "2025-26"]);
  });
});
