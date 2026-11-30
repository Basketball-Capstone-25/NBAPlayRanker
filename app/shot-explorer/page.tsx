import { redirect } from "next/navigation";

// Browsing shots now lives in the Data Explorer's play-by-play view. Old links still work.
export default function ShotExplorerPage() {
  redirect("/data-explorer?dataset=shots");
}
