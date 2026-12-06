import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import RankedPlayList from "../app/ui/recommendation/_components/RankedPlayList";

const plays = [
  { playType: "PRBallHandler", ppp: 1.084, shotZone: "Mid-range" },
  { playType: "Spotup", ppp: 1.0612, shotZone: "Corner 3" },
  { playType: "Cut", ppp: 1.04 },
];

describe("Context ML ranked list (SCRUM-795)", () => {
  it("shows rank, a Run call on #1, play, shot zone and expected PPP", () => {
    const html = renderToStaticMarkup(<RankedPlayList plays={plays} current topPicks={new Set([0])} />);
    expect(html).toContain('aria-label="Ranked plays"');
    expect(html.match(/<li/g)).toHaveLength(3);
    expect(html).toContain("Run Pick-and-Roll (Ball Handler)");
    expect(html).toContain("Shot zone: Mid-range");
    expect(html).toContain("Shot zone: Corner 3");
    expect(html).not.toContain("vs season baseline");
    expect(html).toContain("1.08");
    expect(html).toContain("1.06");
    expect(html.match(/expected PPP/g)).toHaveLength(3);
    expect(html.match(/data-testid="top-pick-badge"/g)).toHaveLength(1);
  });

  it("skips the shot zone line when a play has none", () => {
    const html = renderToStaticMarkup(<RankedPlayList plays={[plays[2]]} current topPicks={new Set([0])} />);
    expect(html).not.toContain("Shot zone:");
  });

  it("marks every tied top play", () => {
    const html = renderToStaticMarkup(<RankedPlayList plays={plays} current topPicks={new Set([0, 1])} tied />);
    expect(html.match(/Tied #1/g)).toHaveLength(2);
    expect(html.match(/topPickRow/g)).toHaveLength(2);
  });

  it("hides the Run call while the situation has changed", () => {
    const html = renderToStaticMarkup(<RankedPlayList plays={plays} current={false} topPicks={new Set([0])} />);
    expect(html).not.toContain("top-pick-action");
  });

  it("shows the edge over the league average when it is known", () => {
    const html = renderToStaticMarkup(
      <RankedPlayList plays={[{ ...plays[0], edge: 0.048, leagueRef: 1.131 }, { ...plays[1], edge: -0.012 }]} current topPicks={new Set([0])} />,
    );
    expect(html).toContain("league avg 1.13 ");
    expect(html).toContain('data-gain="true">+0.05 edge');
    expect(html).toContain('data-gain="false">-0.01 edge');
    expect(html.match(/[+-]\d\.\d\d edge/g)).toHaveLength(2);
  });

  it("renders nothing for empty results", () => {
    expect(renderToStaticMarkup(<RankedPlayList plays={[]} current topPicks={new Set()} />)).toBe("");
  });
});

describe("best shots", () => {
  it("shows each best shot with its make chance only", () => {
    const play = { ...plays[0], ppp: 1.048,
      shots: [{ shot_type: "Layup", points: 2, make_prob: 0.61, expected_points: 1.22, change_vs_usual: -0.02 },
              { shot_type: "Pullup", points: 3, make_prob: 0.33, expected_points: 0.99, change_vs_usual: -0.05 }] };
    const html = renderToStaticMarkup(<RankedPlayList plays={[play]} current topPicks={new Set([0])} />);
    expect(html).not.toContain("Stage 1 ML");
    expect(html).toContain("Layup 61%");
    expect(html).toContain("3PT Pullup 33%");
    expect(html).not.toContain("pts");
  });
});
