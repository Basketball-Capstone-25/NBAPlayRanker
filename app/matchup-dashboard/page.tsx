import MatchupDashboardClient from "../ui/recommendation/_components/MatchupDashboardClient";
import WorkspaceAccessNotice from "../ui/_shared/components/WorkspaceAccessNotice";

export default async function MatchupDashboardPage({ searchParams }: { searchParams: Promise<{ access?: string }> }) {
  const { access } = await searchParams;
  return (
    <>
      {access === "wrong-workspace" && <WorkspaceAccessNotice role="coach" />}
      <MatchupDashboardClient />
    </>
  );
}
