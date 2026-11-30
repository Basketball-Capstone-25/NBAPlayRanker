import { redirect } from "next/navigation";

// How the shot model was built now sits under its results on Shot Model Metrics. Old links still work.
export default function ShotStatisticalAnalysisPage() {
  redirect("/shot-model-metrics");
}
