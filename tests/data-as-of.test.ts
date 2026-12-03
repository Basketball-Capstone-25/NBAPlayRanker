import { describe, expect, it } from "vitest";
import { dataAsOfLabel } from "../app/ui/_shared/components/DataAsOf";

const dataset = (id: string, pulled_at: string | null, status = "available") => ({
  id, name: id, file: "", source: "", status, version: null, pulled_at, seasons: [], row_count: null, columns: [],
});

describe("data as of (SCRUM-847)", () => {
  it("shows the pull date of the play-type and shot data", () => {
    expect(dataAsOfLabel([dataset("synergy", "2026-11-22T03:15:23+00:00"), dataset("shots", "2026-11-30T10:00:00+00:00")]))
      .toBe("Data as of: play types 2026-11-22 · shots 2026-11-30");
  });

  it("says when a date is not recorded instead of hiding it", () => {
    expect(dataAsOfLabel([dataset("synergy", null), dataset("shots", "2026-11-30", "unavailable")]))
      .toBe("Data as of: play types date not recorded · shots date not recorded");
  });
});
