import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchMlAnalysis } from "../app/infrastructure/api-client";

vi.mock("../lib/supabase/client", () => ({
  createClient: () => ({ auth: { getSession: async () => ({ data: { session: null } }) } }),
}));

describe("play-type correlation filter results", () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    { dropped: ["REL_LEAGUE", "FG_PCT"] },
    { removed: ["REL_LEAGUE", "FG_PCT"] },
  ])("keeps the server’s excluded columns under the name used by the table", async columns => {
    const filter = { threshold: 0.9, kept: ["EFG_PCT"], ...columns };
    vi.stubGlobal("fetch", async () => Response.json({ feature_selection: { correlation_filter: filter } }));

    const result = await fetchMlAnalysis();
    expect(result.feature_selection.correlation_filter).toEqual({
      ...filter,
      dropped: ["REL_LEAGUE", "FG_PCT"],
    });
  });
});
