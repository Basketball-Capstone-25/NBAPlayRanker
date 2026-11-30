import { redirect } from "next/navigation";

// The heatmap, its filters and PNG download now live on Shot Plan. Old links still work.
export default function ShotHeatmapPage() {
  redirect("/shot-plan");
}
