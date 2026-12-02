import DataExplorerClient from "../ui/data-explorer/DataExplorerClient";

export default async function DataExplorerPage({ searchParams }: { searchParams: Promise<{ dataset?: string }> }) {
  const { dataset } = await searchParams;
  return <DataExplorerClient initialDataset={dataset === "shots" ? "shots" : "synergy"} />;
}
