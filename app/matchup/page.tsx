import { redirect } from "next/navigation";

// The Baseline page moved to /baseline (analyst workspace). Old links still work.
export default function MatchupPage() {
  redirect("/baseline");
}
