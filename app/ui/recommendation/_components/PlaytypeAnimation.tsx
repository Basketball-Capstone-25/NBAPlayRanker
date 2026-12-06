"use client";

// UI Layer — "See how it's run" for a ranked play on Game context (UC26 View Play on Court Diagram).
// The GIFs are pre-built offline by backend/data/etl/build_playtype_animations.py into
// public/playtype-animations/, so opening one costs no API call. Collapsed by default to keep
// the ranking quick to read.

import React from "react";
import { playtypeName } from "../../../domain/playtype-dashboard";

/** Play types that have a pre-built animation. Add a key here after building its GIFs. */
export const ANIMATED_PLAY_TYPES: ReadonlySet<string> = new Set(["PRBallHandler", "PRRollMan", "Spotup"]);

/** True when a pre-built animation exists for the play type. */
export function hasPlaytypeAnimation(playType: string): boolean {
  return ANIMATED_PLAY_TYPES.has(playType);
}

/** Collapsed link under a play card that opens the play's court sequence; renders nothing for other plays.
 * `compact` shows the court alone, for narrow cards. */
export default function PlaytypeAnimation({ playType, compact = false }: { playType: string; compact?: boolean }) {
  if (!hasPlaytypeAnimation(playType)) return null;
  const name = playtypeName(playType);
  return (
    <details className="moreInfo" data-testid="play-animation" style={{ marginTop: 8 }}>
      <summary>See how {name} is run</summary>
      <div style={{ display: "grid", gap: 8, marginTop: 8, maxWidth: compact ? 380 : 860 }}>
        <img src={compact ? `/playtype-animations/${playType}-court.gif` : `/playtype-animations/${playType}.gif`}
          alt={`Animated sequence of a ${name} play on the court`} loading="lazy" style={{ width: "100%", height: "auto" }} />
      </div>
    </details>
  );
}
