import { describe, expect, it } from "vitest";
import { strongestShotPattern } from "../app/domain/shot-pattern";

const matchup = { season: "2024-25", our_team: "TOR", opp_team: "BOS" };

function attempts(shot: string, zone: string, count: number, makes: number) {
  return Array.from({ length: count }, (_, index) => ({
    SEASON_STR: matchup.season, TEAM_ABBR: matchup.our_team, OPP_ABBR: matchup.opp_team,
    SHOT_TYPE: shot, ZONE: zone, IS_MAKE: index < makes ? 1 : 0,
  }));
}

function sample(...groups: ReturnType<typeof attempts>[]) {
  const rows = groups.flat();
  return { season: "2024-25", team: "TOR", opp: "BOS", total_rows: rows.length, returned_rows: rows.length, rows };
}

describe("head-to-head shooting evidence", () => {
  it("picks the highest lift on the full sample and rejects a small high-percentage group", () => {
    const shots = sample(
      attempts("Layup", "rim", 84, 51),
      attempts("Floater", "paint", 38, 23),
      attempts("Dunk", "rim", 10, 9),
      attempts("Jump Shot", "arc3", 224, 81),
    );
    const pattern = strongestShotPattern(shots, matchup);
    expect(pattern).toMatchObject({ shotType: "Layup", zone: "rim", makes: 51, attempts: 84, total: 356 });
    expect(pattern?.support).toBeCloseTo(51 / 356);
    expect(pattern?.confidence).toBeCloseTo(51 / 84);
    expect(pattern?.lift).toBeCloseTo((51 / 84) / (164 / 356));
  });

  it("includes exactly 20 attempts, 5% support and 55% confidence", () => {
    const shots = sample(attempts("Layup", "rim", 20, 11), attempts("Jump Shot", "arc3", 200, 60));
    expect(strongestShotPattern(shots, matchup)).toMatchObject({ attempts: 20, support: 0.05, confidence: 0.55 });
  });

  it.each([
    ["too few attempts", 19, 18, 100, 40],
    ["low support", 24, 15, 334, 153],
    ["low confidence", 64, 35, 100, 45],
    ["no lift", 20, 12, 40, 24],
    ["no makes", 20, 0, 100, 0],
  ] as const)("hides the note for %s", (_, count, made, others, otherMakes) => {
    const shots = sample(attempts("Layup", "rim", count, made), attempts("Jump Shot", "arc3", others, otherMakes));
    expect(strongestShotPattern(shots, matchup)).toBeNull();
  });

  it("keeps unclassified shots in the denominator and breaks equal rates by sample size", () => {
    const shots = sample(attempts("Floater", "paint", 20, 12), attempts("Layup", "rim", 40, 24), attempts("Other", "unknown", 40, 4));
    expect(strongestShotPattern(shots, matchup)).toMatchObject({ shotType: "Layup", overallRate: 0.4 });
  });

  it("rejects missing, truncated, filtered, mismatched and malformed samples", () => {
    const shots = sample(attempts("Layup", "rim", 20, 12), attempts("Jump Shot", "arc3", 20, 4));
    for (const invalid of [
      null, { ...shots, total_rows: 50 }, { ...shots, returned_rows: 39 },
      { ...shots, zone: "rim" }, { ...shots, shot_type: "Layup" }, { ...shots, opp: "CLE" },
      { ...shots, rows: shots.rows.map(row => ({ ...row, TEAM_ABBR: "CLE" })) },
      { ...shots, rows: shots.rows.map(row => ({ ...row, IS_MAKE: null })) },
    ]) {
      expect(strongestShotPattern(invalid, matchup)).toBeNull();
    }
  });
});
