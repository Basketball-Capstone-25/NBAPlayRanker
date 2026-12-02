import { redirect } from "next/navigation";

export default function ShotStatisticalAnalysisPage() {
  redirect("/statistical-analysis?dataset=shots");
}
