// Domain layer — puts a points-per-100 gap in basketball terms using the recorded team offences.

export type OffenceRow = { TEAM_ABBREVIATION?: string; SIDE?: string; POSS?: number; PPP?: number };
export type TeamOffence = { team: string; per100: number };

/** Each team's points per 100 possessions across its offensive play types, best first. */
export function teamOffences(rows: readonly OffenceRow[]): TeamOffence[] {
  const totals = new Map<string, { points: number; poss: number }>();
  for (const row of rows) {
    const team = String(row.TEAM_ABBREVIATION ?? "");
    const poss = Number(row.POSS), ppp = Number(row.PPP);
    if (!team || (row.SIDE && row.SIDE !== "offense") || !(poss > 0) || !Number.isFinite(ppp)) continue;
    const total = totals.get(team) ?? { points: 0, poss: 0 };
    total.points += ppp * poss;
    total.poss += poss;
    totals.set(team, total);
  }
  return [...totals.entries()]
    .map(([team, t]) => ({ team, per100: (100 * t.points) / t.poss }))
    .sort((a, b) => b.per100 - a.per100);
}

/** Where the lowest-scoring offence would rank if it scored `gap` more points per 100 possessions. */
export function lowestOffenceLift(offences: readonly TeamOffence[], gap: number) {
  if (offences.length < 2 || !(gap > 0)) return null;
  const lowest = offences[offences.length - 1];
  const lifted = lowest.per100 + gap;
  const newRank = 1 + offences.filter((o) => o.team !== lowest.team && o.per100 > lifted).length;
  return { team: lowest.team, from: lowest.per100, to: lifted, fromRank: offences.length, toRank: newRank, teams: offences.length };
}
