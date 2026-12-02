import { redirect } from "next/navigation";

export default function ShotModelMetricsPage() {
  redirect("/model-metrics?dataset=shots");
}
