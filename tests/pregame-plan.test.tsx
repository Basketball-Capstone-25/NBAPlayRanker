import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("../lib/supabase/client", () => ({ createClient: () => ({ auth: { getSession: async () => ({ data: { session: null } }) } }) }));
import PregamePlanClient, { PlanSheet, focusLabel, PREGAME_SITUATION } from "../app/ui/gameplan/_components/PregamePlanClient";

const play = (playType: string, finalPPP: number) => ({
  playType, finalPPP, edge: 0.05, leagueRef: finalPPP - 0.05, mlPPP: finalPPP, baselinePPP: 1, deltaPPP: 0, contextLabel: "",
  rationale: "", shotZone: "", contextMult: 1, contextModelled: true, threesPerPoss: null, conditionsApplied: "", conditionsNoted: "",
  shotOptions: [{ shot_type: "Layup", points: 2, share: 0.6, make_prob: 0.6, expected_points: 1.2, change_vs_usual: 0 }], raw: {},
});

describe("pre-game plan", () => {
  it("has only matchup inputs, an offence/defence focus and the generate button after them", () => {
    const html = renderToStaticMarkup(<PregamePlanClient />);
    expect(html).not.toContain("Score margin");
    expect(html).not.toContain("Time left");
    expect(html).toContain("Offence");
    expect(html).toContain("Defence");
    expect(html.indexOf("Opponent")).toBeLessThan(html.indexOf("Generate gameplan"));
    expect(html).toContain("Missing input: choose season, our team, opponent.");
  });

  it("ranks at a neutral situation, where the shot model leaves Stage 1 unchanged", () => {
    expect(PREGAME_SITUATION).toEqual({ margin: 0, period: 2, timeRemaining: 360 });
  });

  it("describes the focus in plain words", () => {
    expect(focusLabel(0)).toMatch(/^Offence first/);
    expect(focusLabel(50)).toMatch(/^Balanced/);
    expect(focusLabel(100)).toMatch(/^Defence first/);
  });

  it("prints the plays with their shots, counters and the sections that have data", () => {
    const html = renderToStaticMarkup(<PlanSheet notes="" setNotes={() => {}} plan={{
      key: "k", seasons: "2024-25", profileSeason: "2024-25", our: "TOR", opp: "BOS", focus: 50,
      plays: [play("Cut", 1.3), play("Spotup", 1.1)], dashboard: null, ourDefense: null, outcomes: null, profiles: null, createdAt: "today",
    }} />);
    expect(html).toContain("TOR vs BOS");
    expect(html).toContain("1. Plays to run");
    expect(html).toContain("Layup (2)");
    expect(html).toContain("If they switch");
    expect(html).toContain("Their play mix is unavailable");
  });
});
