"use client";

// UI Layer — choose one or more past seasons (SCRUM-987).

import React from "react";
import { parseSeasonSelection, toggleSeason } from "../../../domain/season-selection";

/** Checkbox group whose value is a comma-separated list of seasons. */
export default function SeasonMultiSelect({
  seasons,
  value,
  onChange,
}: {
  seasons: readonly string[];
  value: string;
  onChange: (value: string) => void;
}) {
  const chosen = new Set(parseSeasonSelection(value));
  return (
    <fieldset className="seasonPicker" style={{ border: 0, margin: 0, padding: 0, minWidth: 0, gridColumn: "1 / -1" }}>
      <legend style={{ fontWeight: 700, fontSize: 13, padding: 0 }}>Seasons</legend>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 6 }} role="group" aria-label="Seasons to base the ranking on">
        {seasons.length === 0 ? <span className="muted">Choose a season once options load.</span> : null}
        {seasons.map((s) => (
          <label key={s} className="badge" style={{ cursor: "pointer", display: "inline-flex", alignItems: "center", gap: 4 }}>
            <input type="checkbox" checked={chosen.has(s)} onChange={() => onChange(toggleSeason(value, s))} />
            {s}
          </label>
        ))}
      </div>
      <p className="muted" style={{ fontSize: 12, margin: "6px 0 0" }}>
        Pick the seasons that look most like today&apos;s rosters for a sharper read, or add more seasons for a bigger sample.
      </p>
    </fieldset>
  );
}
