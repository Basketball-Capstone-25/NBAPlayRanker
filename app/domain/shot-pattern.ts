// SCRUM-500: observed makes for a shot type and zone in one head-to-head matchup.
type ShotSample = {
  season: string;
  team: string;
  opp?: string | null;
  shot_type?: string | null;
  zone?: string | null;
  total_rows: number;
  returned_rows: number;
  rows: readonly Record<string, unknown>[];
};

type Matchup = { season: string; our_team: string; opp_team: string };
type ShotGroup = { shotType: string; zone: string; attempts: number; makes: number };

export type ShotPattern = ShotGroup & {
  total: number;
  overallRate: number;
  support: number;
  confidence: number;
  lift: number;
};

const zoneLabels: Record<string, string> = {
  rim: "at the rim",
  paint: "in the paint",
  mid: "from midrange",
  corner3: "from the corner three-point line",
  arc3: "from above the break",
};

/** Select the strongest shot type + zone → make rule, using all matchup attempts as the base. */
export function strongestShotPattern(sample: ShotSample | null, matchup: Matchup): ShotPattern | null {
  if (!sample || sample.season !== matchup.season || sample.team !== matchup.our_team ||
      sample.opp !== matchup.opp_team || sample.shot_type || sample.zone) return null;
  const total = sample.rows.length;
  if (total < 20 || sample.total_rows !== total || sample.returned_rows !== total) return null;

  const groups = new Map<string, ShotGroup>();
  let totalMakes = 0;
  for (const row of sample.rows) {
    if (row?.SEASON_STR !== sample.season || row.TEAM_ABBR !== sample.team || row.OPP_ABBR !== sample.opp) return null;
    const { SHOT_TYPE: shotType, ZONE: zone, IS_MAKE: made } = row;
    if (made !== 0 && made !== 1) return null;
    totalMakes += made;
    // An unclassified shot still counts toward the team's overall shooting percentage.
    if (typeof shotType !== "string" || !shotType.trim() || shotType === "Other" ||
        typeof zone !== "string" || typeof zoneLabels[zone] !== "string") continue;
    const key = `${zone}:${shotType}`;
    const group = groups.get(key) ?? { shotType, zone, attempts: 0, makes: 0 };
    group.attempts++;
    group.makes += made;
    groups.set(key, group);
  }
  if (!totalMakes) return null;
  const overallRate = totalMakes / total;
  const qualifying: ShotPattern[] = [];
  for (const group of groups.values()) {
    const support = group.makes / total;
    const confidence = group.makes / group.attempts;
    const lift = confidence / overallRate;
    if (group.attempts >= 20 && support >= 0.05 && confidence >= 0.55 && lift > 1) {
      qualifying.push({ ...group, total, overallRate, support, confidence, lift });
    }
  }
  qualifying.sort((a, b) => b.lift - a.lift || b.attempts - a.attempts ||
    a.shotType.localeCompare(b.shotType) || a.zone.localeCompare(b.zone));
  return qualifying[0] ?? null;
}

export function describeShotPattern(pattern: ShotPattern, matchup: Matchup): string {
  const { makes, attempts, shotType, zone, confidence, overallRate, total } = pattern;
  const condition = `${shotType.toLowerCase()}s ${zoneLabels[zone]}`;
  return `${matchup.our_team} made ${makes} of ${attempts} ${condition} against ${matchup.opp_team} (${(confidence * 100).toFixed(1)}%), ` +
    `compared with ${(overallRate * 100).toFixed(1)}% across all ${total} attempts in this matchup.`;
}
