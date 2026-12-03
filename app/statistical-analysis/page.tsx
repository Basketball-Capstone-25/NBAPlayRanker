import AnalystDatasetHeader from "../ui/analytics/AnalystDatasetHeader";
import StatisticalAnalysisPageClient from "../ui/analytics/_components/StatisticalAnalysisPageClient";
import styles from "../ui/data-explorer/AnalystWorkspace.module.css";

// Feature Analysis covers the Stage 1 play-type model only; shots are left out for now.
export default function StatisticalAnalysisPage() {
  return (
    <div className={styles.workspace}>
      <AnalystDatasetHeader page="/statistical-analysis" dataset="synergy" />
      <StatisticalAnalysisPageClient />
    </div>
  );
}
