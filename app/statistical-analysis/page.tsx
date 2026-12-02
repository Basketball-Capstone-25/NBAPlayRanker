import AnalystDatasetHeader from "../ui/analytics/AnalystDatasetHeader";
import StatisticalAnalysisPageClient from "../ui/analytics/_components/StatisticalAnalysisPageClient";
import ShotStatisticalAnalysisPageClient from "../ui/shot-analysis/_components/ShotStatisticalAnalysisPageClient";
import styles from "../ui/data-explorer/AnalystWorkspace.module.css";

type Params = { dataset?: string; view?: string };

export default async function StatisticalAnalysisPage({ searchParams }: { searchParams: Promise<Params> }) {
  const { dataset, view } = await searchParams;
  const shots = dataset === "shots";
  const initialTab = view === "tuning" ? "models" : "overview";
  return (
    <div className={styles.workspace}>
      <AnalystDatasetHeader page="/statistical-analysis" dataset={shots ? "shots" : "synergy"} />
      {shots ? <ShotStatisticalAnalysisPageClient /> : <StatisticalAnalysisPageClient key={initialTab} initialTab={initialTab} />}
    </div>
  );
}
