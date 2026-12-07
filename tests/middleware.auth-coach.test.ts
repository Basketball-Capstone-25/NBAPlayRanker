import { beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";

const mockGetUser = vi.fn();
const mockSingle = vi.fn();

vi.mock("@supabase/ssr", () => ({
  createServerClient: () => ({
    auth: {
      getUser: mockGetUser,
    },
    from: () => ({
      select: () => ({
        eq: () => ({
          single: mockSingle,
        }),
      }),
    }),
  }),
}));

import { middleware } from "../middleware";

describe("Coach access control in middleware", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env.NEXT_PUBLIC_SUPABASE_URL = "https://test.supabase.co";
    process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY = "test-key";
  });

  it("explains the redirect when an analyst opens a coach route", async () => {
    mockGetUser.mockResolvedValue({ data: { user: { id: "a1" } } });
    mockSingle.mockResolvedValue({ data: { role: "analyst" } });
    const res = await middleware(new NextRequest("http://localhost:3000/context"));
    expect(res.headers.get("location")).toBe("http://localhost:3000/data-explorer?access=wrong-workspace");
  });

  it("redirects signed-in coach from auth page to /matchup-dashboard", async () => {
    mockGetUser.mockResolvedValue({
      data: { user: { id: "c1", user_metadata: { role: "coach" } } },
    });
    mockSingle.mockResolvedValue({ data: { role: "coach" } });

    const req = new NextRequest("http://localhost:3000/login");
    const res = await middleware(req);

    expect(res.status).toBeGreaterThanOrEqual(300);
    expect(res.status).toBeLessThan(400);
    expect(res.headers.get("location")).toContain("/matchup-dashboard");
  });

  it("redirects coach away from the analyst Baseline page", async () => {
    mockGetUser.mockResolvedValue({ data: { user: { id: "c4" } } });
    mockSingle.mockResolvedValue({ data: { role: "coach" } });
    const res = await middleware(new NextRequest("http://localhost:3000/baseline"));
    expect(res.headers.get("location")).toContain("/matchup-dashboard");
  });

  it("allows coach to access /context", async () => {
    mockGetUser.mockResolvedValue({
      data: { user: { id: "c2", user_metadata: { role: "coach" } } },
    });
    mockSingle.mockResolvedValue({ data: { role: "coach" } });

    const req = new NextRequest("http://localhost:3000/context");
    const res = await middleware(req);

    expect(res.status).toBe(200);
    expect(res.headers.get("location")).toBeNull();
  });

  it("redirects coach away from analyst-only /data-explorer", async () => {
    mockGetUser.mockResolvedValue({
      data: { user: { id: "c3", user_metadata: { role: "coach" } } },
    });
    mockSingle.mockResolvedValue({ data: { role: "coach" } });

    const req = new NextRequest("http://localhost:3000/data-explorer");
    const res = await middleware(req);

    expect(res.status).toBeGreaterThanOrEqual(300);
    expect(res.status).toBeLessThan(400);
    expect(res.headers.get("location")).toContain("/matchup-dashboard");
  });

  it("ignores a self-assigned coach claim when the profile is pending", async () => {
    mockGetUser.mockResolvedValue({
      data: { user: { id: "pending", user_metadata: { role: "coach" } } },
    });
    mockSingle.mockResolvedValue({ data: { role: null } });
    const res = await middleware(new NextRequest("http://localhost:3000/context"));
    expect(res.headers.get("location")).toBe("http://localhost:3000/login?access=pending");
  });

  it("keeps the login page available for a pending account", async () => {
    mockGetUser.mockResolvedValue({
      data: { user: { id: "pending", user_metadata: { role: "coach" } } },
    });
    mockSingle.mockResolvedValue({ data: { role: null } });
    const res = await middleware(new NextRequest("http://localhost:3000/login?access=pending"));
    expect(res.status).toBe(200);
    expect(res.headers.get("location")).toBeNull();
  });

  it("denies access when a profile cannot be loaded instead of trusting metadata", async () => {
    mockGetUser.mockResolvedValue({
      data: { user: { id: "offline", user_metadata: { role: "coach" } } },
    });
    mockSingle.mockRejectedValue(new Error("offline"));
    const res = await middleware(new NextRequest("http://localhost:3000/context"));
    expect(res.headers.get("location")).toBe("http://localhost:3000/login?access=pending");
  });
});
