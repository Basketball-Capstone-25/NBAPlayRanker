"use client";

import { useEffect } from "react";

export default function WorkspaceAccessNotice({ role }: { role: "coach" | "analyst" }) {
  useEffect(() => {
    // Refreshing or bookmarking the workspace should open it normally.
    const url = new URL(window.location.href);
    if (url.searchParams.get("access") === "wrong-workspace") {
      url.searchParams.delete("access");
      window.history.replaceState(window.history.state, "", url);
    }
  }, []);

  return (
    <p className="card" role="status" style={{ padding: "10px 14px" }}>
      {role === "coach"
        ? "That page is for analysts. You’re back in the coach workspace."
        : "That page is for coaches. You’re back in the analyst workspace."}
    </p>
  );
}
