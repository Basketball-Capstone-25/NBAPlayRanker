import Link from "next/link";
import AnalystDatasetHeader from "../ui/analytics/AnalystDatasetHeader";
import tabs from "../ui/analytics/AnalystDatasetHeader.module.css";
import ContextModelPanel from "../ui/analytics/_components/ContextModelPanel";
import ModelMetricsPageClient from "../ui/analytics/_components/ModelMetricsPageClient";
import ShotModelMetricsPageClient from "../ui/shot-analysis/_components/ShotModelMetricsPageClient";
import styles from "../ui/data-explorer/AnalystWorkspace.module.css";

type Params = { dataset?: string; view?: string };

export default async function ModelMetricsPage({ searchParams }: { searchParams: Promise<Params> }) {
  const { dataset, view } = await searchParams;
  const shots = dataset === "shots";
  const context = view === "context";
  return (
    <div className={styles.workspace}>
      <AnalystDatasetHeader page="/model-metrics" dataset={shots ? "shots" : "synergy"} />
      {shots ? <>
        <nav aria-label="Shot evaluation" className={tabs.views}>
          <Link href="/model-metrics?dataset=shots" scroll={false} aria-current={!context ? "page" : undefined}>Points per shot</Link>
          <Link href="/model-metrics?dataset=shots&view=context" scroll={false} aria-current={context ? "page" : undefined}>Game context model</Link>
        </nav>
        {context ? <div className="card"><ContextModelPanel /></div> : <ShotModelMetricsPageClient />}
      </> : <ModelMetricsPageClient />}
    </div>
  );
}
