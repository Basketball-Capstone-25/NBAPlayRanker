import DataExplorerClient from "../ui/data-explorer/DataExplorerClient";
import WorkspaceAccessNotice from "../ui/_shared/components/WorkspaceAccessNotice";

export default async function DataExplorerPage({ searchParams }: { searchParams: Promise<{ dataset?: string; access?: string }> }) {
  const { dataset, access } = await searchParams;
  return (
    <>
      {access === "wrong-workspace" && <WorkspaceAccessNotice role="analyst" />}
      <DataExplorerClient initialDataset={dataset === "shots" ? "shots" : "synergy"} />
    </>
  );
}
