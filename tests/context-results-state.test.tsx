import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
vi.mock("../lib/supabase/client", () => ({ createClient: () => ({}) }));
vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams() }));
import { ContextRankCards, ContextResults } from "../app/ui/recommendation/_components/ContextPageClient";
import { topPickIndexes } from "../app/domain/top-pick";

const render = (current: boolean, loading = false, hasRows = true) => renderToStaticMarkup(
  <ContextResults current={current} loading={loading} hasRows={hasRows} matchupLabel={current ? "TOR vs BOS • 2024-25" : "LAL vs DEN • 2024-25"}>
    <p>Previous TOR ranking: Cut 1.237</p><table><tbody><tr><td>Previous breakdown 0.047</td></tr></tbody></table>
  </ContextResults>,
);

describe("Context results after controls change", () => {
  it("hides the old ranking and breakdown instead of relabelling them as the new matchup", () => {
    const html = render(false);
    expect(html).not.toContain("Previous TOR ranking");
    expect(html).not.toContain("Previous breakdown");
    expect(html).not.toContain("LAL vs DEN");
    expect(html).toContain("Inputs changed. Run Context + ML again.");
  });
  it("keeps completed current results and their heading visible", () => {
    const html = render(true);
    expect(html).toContain("Previous TOR ranking");
    expect(html).toContain("Previous breakdown");
    expect(html).toContain("TOR vs BOS");
  });
  it("suppresses result content and matchup heading while loading", () => {
    const html = render(false, true);
    expect(html).toContain("Generating ML + context ranking");
    expect(html).not.toContain("Previous TOR ranking");
    expect(html).not.toContain("LAL vs DEN");
  });
});

type RankedRow = React.ComponentProps<typeof ContextRankCards>["rows"][number];

function rankedRow(playType: string, ppp: number, updates: Partial<RankedRow> = {}): RankedRow {
  return {
    playType,
    finalPPP: ppp,
    finalPPP_display: ppp,
    baselinePPP: 0.9,
    mlPPP: 1.05,
    deltaPPP: ppp - 0.9,
    deltaPPP_display: ppp - 0.9,
    edge_display: ppp - 1,
    contextLabel: "Q4 0:30, down 3",
    contextModelled: true,
    rationale: "ML model internals",
    raw: {},
    ...updates,
  };
}

const renderCards = (rows: RankedRow[]) => renderToStaticMarkup(
  <ContextRankCards rows={rows} topPicks={new Set(topPickIndexes(rows.map((row) => row.finalPPP_display)))} current />,
);

describe("Game Context ranked list", () => {
  it("shows five plays together with a call, zone, reason and make chance on the first", () => {
    const html = renderCards([
      rankedRow("PRRollMan", 1.024, {
        shotZone: "At the rim",
        shotOptions: [{ shot_type: "Layup", points: 2, share: 0.4, make_prob: 0.61, expected_points: 1.22, change_vs_usual: 0.03 }],
      }),
      rankedRow("Postup", 0.968),
      rankedRow("Spotup", 0.847),
      rankedRow("OffScreen", 0.835),
      rankedRow("Isolation", 0.829),
    ]);
    expect(html.match(/<ol\b/g)).toHaveLength(1);
    expect(html.match(/<li\b/g)).toHaveLength(5);
    expect(html.match(/expected PPP/g)).toHaveLength(5);
    expect(html.split("</li>")[0]).toContain("Run Pick-and-Roll (Roll Man)");
    expect(html.match(/data-testid="top-pick-action"/g)).toHaveLength(1);
    expect(html).toContain("Shot zone: At the rim");
    expect(html).toContain("Highest expected scoring for Q4 0:30, down 3.");
    expect(html).toContain("Layup 61%");
    expect(html).not.toContain("leads in most matchups");
    expect(html).not.toContain("ML model internals");
    expect(html).not.toContain("vs season baseline");
  });

  it("labels both tied plays and keeps a single call at the top", () => {
    const html = renderCards([rankedRow("PRRollMan", 1.024), rankedRow("Spotup", 1.024), rankedRow("Handoff", 0.95)]);
    expect(html.match(/data-testid="top-pick-action"/g)).toHaveLength(1);
    expect(html).toContain("Tied for the highest expected scoring for Q4 0:30, down 3.");
    expect(html).toMatch(/Spotup<span[^>]*>Tied #1<\/span>/);
    expect(html.match(/data-testid="top-pick-badge"/g)).toHaveLength(2);
  });

  it("discloses the unadjusted fallback without fabricating a shot zone", () => {
    const html = renderCards([rankedRow("Misc", 0.99, { contextModelled: false })]);
    expect(html).toContain("The estimate uses matchup data alone, so adjust for the clock and score.");
    expect(html).not.toContain("Shot zone");
    expect(html).not.toContain("Highest expected scoring for Q4");
  });
});
