import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  linkedSeasons,
  parseSeasonSelection,
  seasonSelectionLabel,
  seasonSelectionValue,
  toggleSeason,
} from "../app/domain/season-selection";
import SeasonMultiSelect from "../app/ui/_shared/components/SeasonMultiSelect";

describe("season selection (SCRUM-987)", () => {
  it("keeps distinct seasons in order", () => {
    expect(parseSeasonSelection("2024-25, 2023-24,2024-25")).toEqual(["2023-24", "2024-25"]);
    expect(seasonSelectionValue(["2024-25", "2023-24"])).toBe("2023-24,2024-25");
    expect(seasonSelectionLabel("2024-25,2023-24")).toBe("2023-24 + 2024-25");
  });

  it("adds and removes one season at a time", () => {
    expect(toggleSeason("", "2024-25")).toBe("2024-25");
    expect(toggleSeason("2024-25", "2023-24")).toBe("2023-24,2024-25");
    expect(toggleSeason("2023-24,2024-25", "2024-25")).toBe("2023-24");
  });

  it("drops seasons a link carries that cannot be chosen", () => {
    expect(linkedSeasons("2025-26,2026-27", ["2024-25", "2025-26"])).toBe("2025-26");
  });

  it("renders a checkbox for each season and ticks the chosen ones", () => {
    const html = renderToStaticMarkup(<SeasonMultiSelect seasons={["2023-24", "2024-25"]} value="2024-25" onChange={() => {}} />);
    expect(html.match(/type="checkbox"/g)).toHaveLength(2);
    expect(html.match(/checked=""/g)).toHaveLength(1);
  });
});
