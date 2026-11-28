// app/domain/season-selection.ts
//
// SCRUM-987: coaches can base a recommendation on one or more completed
// seasons. The selection travels as one comma-separated value (for example
// "2023-24,2024-25") so request keys, links and exports keep a single field.

/** Split a selection into distinct seasons, oldest first. */
export function parseSeasonSelection(value: string | null | undefined): string[] {
  return [...new Set((value ?? "").split(/[,+]/).map((s) => s.trim()).filter(Boolean))].sort();
}

/** Join seasons into the value sent to the API. */
export function seasonSelectionValue(seasons: readonly string[]): string {
  return parseSeasonSelection(seasons.join(",")).join(",");
}

/** Keep only seasons that may be chosen; unknown ones from a link are dropped. */
export function linkedSeasons(value: string | null | undefined, allowed: readonly string[]): string {
  return seasonSelectionValue(parseSeasonSelection(value).filter((s) => allowed.includes(s)));
}

/** Add or remove one season. */
export function toggleSeason(value: string, season: string): string {
  const chosen = parseSeasonSelection(value);
  return seasonSelectionValue(chosen.includes(season) ? chosen.filter((s) => s !== season) : [...chosen, season]);
}

/** Readable label, e.g. "2023-24 + 2024-25". */
export function seasonSelectionLabel(value: string): string {
  return parseSeasonSelection(value).join(" + ");
}
