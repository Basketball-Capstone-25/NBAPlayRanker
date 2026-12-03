import AnalystDatasetHeader from "../ui/analytics/AnalystDatasetHeader";
import ContextModelPanel from "../ui/analytics/_components/ContextModelPanel";
import ModelMetricsPageClient from "../ui/analytics/_components/ModelMetricsPageClient";
import styles from "../ui/data-explorer/AnalystWorkspace.module.css";

type Params = { dataset?: string };

export default async function ModelMetricsPage({ searchParams }: { searchParams: Promise<Params> }) {
  const { dataset } = await searchParams;
  const shots = dataset === "shots";
  return (
    <div className={styles.workspace}>
      <AnalystDatasetHeader page="/model-metrics" dataset={shots ? "shots" : "synergy"} />
      {shots ? <ContextModelPanel /> : <ModelMetricsPageClient />}
    </div>
  );
}
