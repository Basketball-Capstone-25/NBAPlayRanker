import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import MatchupDashboard from "../app/ui/recommendation/_components/MatchupDashboardClient";
import GameContext from "../app/ui/recommendation/_components/ContextPageClient";
import Gameplan from "../app/ui/gameplan/_components/PregamePlanClient";

vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams() }));

describe("coach page help", () => {
  it.each([
    ["Matchup dashboard", MatchupDashboard, "pick one to practise"],
    ["Game context", GameContext, "score margin, quarter and time left"],
    ["Gameplan", Gameplan, "Choose your team and opponent to see which plays to practise and where their defense gives up points."],
  ] as const)("starts %s with its instructions collapsed", (_page, Page, instructions) => {
    const html = renderToStaticMarkup(<Page />);
    const note = html.match(/<details([^>]*)><summary>What’s this page for\?<\/summary><p>([^<]+)<\/p><\/details>/);
    expect(note).toBeTruthy();
    expect(note?.[1]).not.toMatch(/\bopen\b/);
    expect(note?.[2]).toContain(instructions);
  });
});
