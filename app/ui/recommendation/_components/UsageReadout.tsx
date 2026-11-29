// Basketball interpretation of a selected point on the usage chart.

"use client";

import React, { useState } from "react";
import { playtypeName, type PlaytypeDashboard } from "../../../domain/playtype-dashboard";
import styles from "./coach-reading.module.css";

/** Start with the best supported PPP difference when available. Match the opponent by play type before comparing its defense. */
export default function UsageReadout({ data }: { data: PlaytypeDashboard }) {
  const rows = data.usage_efficiency.rows;
  const [selected, setSelected] = useState("");
  const suggested = [...rows].filter(row => row.sample_ok).sort((a, b) => b.ppp_delta - a.ppp_delta)[0];
  const row = rows.find(item => item.play_type === selected) ?? suggested ?? rows[0];
  if (!row) return null;
  const defense = data.opponent_defense.rows.find(item => item.play_type === row.play_type);
  const difference = row.ppp_delta * 100;
  const close = Math.abs(difference) < .05;
  const play = playtypeName(row.play_type).toLowerCase();
  const our = data.filters.our, opp = data.filters.opp;
  return <div className={styles.readout}>
    <label className={styles.label}>Pick a play to explain<select value={row.play_type} onChange={event => setSelected(event.target.value)}>
      {rows.map((item, index) => <option value={item.play_type} key={item.play_type}>{index + 1} · {playtypeName(item.play_type)}</option>)}
    </select></label>
    <div className={styles.numbers}>
      <span><em>{our} points per 100 {play} plays</em><strong>{(row.ppp * 100).toFixed(1)}</strong></span>
      <span><em>League points per 100 {play} plays</em><strong>{(row.league_ppp * 100).toFixed(1)}</strong></span>
      <span><em>Share of {our}’s plays that are {play}</em><strong>{row.usage_pct.toFixed(1)}%</strong></span>
    </div>
    <h3>{!row.sample_ok ? `Too few ${play} plays for a clear takeaway`
      : close ? `${our} scores about the league rate on ${play} plays`
      : `${our} scores ${Math.abs(difference).toFixed(1)} ${difference > 0 ? "more" : "fewer"} points per 100 ${play} plays than the league`}</h3>
    <p>{our} runs {play} on {row.usage_pct.toFixed(1)}% of its plays; the average team runs it on {row.league_usage_pct.toFixed(1)}%.</p>
    {defense?.sample_ok && row.sample_ok ? <p>{opp} gives up {(defense.allowed_ppp * 100).toFixed(1)} points per 100 {play} plays; the average defense gives up {(defense.league_allowed_ppp * 100).toFixed(1)}.
      {row.ppp_delta > .0005 && defense.allowed_ppp_delta > .0005 ? ` We score well on it and they defend it poorly, so it is worth a look on film.` : defense.allowed_ppp_delta > .0005 ? ` They struggle to defend it.` : ` They defend it well, so expect it to be harder against them.`}</p>
      : <p>{!row.sample_ok ? "There are not enough plays yet to be confident." : defense ? `${opp} has too few ${play} plays on defense to compare.` : `There is no defensive data for ${opp} on this play.`}</p>}
  </div>;
}
