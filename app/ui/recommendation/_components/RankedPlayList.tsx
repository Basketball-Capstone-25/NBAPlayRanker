"use client";

// UI Layer — Context ML ranked plays in one large, readable list (SCRUM-795).
// Same look as the retired Quick-Call screen: big rank, a direct call on #1,
// the play, its best shot zone, its best shots and expected PPP.
// SCRUM-978: under each PPP, the league average and the edge it adds up from.

import React from "react";
import TopPickCall from "../../_shared/components/TopPickCall";
import TopPickBadge from "../../_shared/components/TopPickBadge";
import styles from "./RankedPlayList.module.css";
import PlaytypeAnimation from "./PlaytypeAnimation";

export type RankedPlay = {
  playType: string;
  ppp: number;
  /** Expected PPP minus the league average for the play type. */
  edge?: number;
  /** League average PPP for the play type, with the same offence/defence weights. */
  leagueRef?: number;
  shotZone?: string;
  /** Best shots for this play in the situation, from the shot model. */
  shots?: readonly { shot_type: string; points: number; make_prob: number; expected_points: number; change_vs_usual: number }[];
};

/** "Layup 61%": one shot option and its make chance. Threes are marked so a 2 and a 3 of the same type stay apart. */
export function shotLabel(shot: NonNullable<RankedPlay["shots"]>[number]): string {
  const name = shot.points === 3 ? `3PT ${shot.shot_type}` : shot.shot_type;
  return `${name} ${Math.round(shot.make_prob * 100)}%`;
}

/** "league avg 1.13 +0.05 edge", with a positive edge in green to show the gain. */
function EdgeLine({ play }: { play: RankedPlay }) {
  const edge = Number(play.edge);
  const league = Number(play.leagueRef);
  const signed = `${edge >= 0 ? "+" : ""}${edge.toFixed(2)}`;
  const gain = Number(edge.toFixed(2)) > 0;
  return (
    <span className={styles.edge}>
      {Number.isFinite(league) ? `league avg ${league.toFixed(2)} ` : null}
      <span className={gain ? styles.edgeGain : undefined} data-testid="edge-value" data-gain={gain}>{`${signed} edge`}</span>
    </span>
  );
}

/** Large ranked list: rank, call on #1, play name, best shot zone, best shots and expected PPP. */
export default function RankedPlayList({
  plays,
  current,
  topPicks,
  tied = false,
  startRank = 1,
}: {
  plays: readonly RankedPlay[];
  /** False while the situation has changed and new results are loading. */
  current: boolean;
  /** Indexes of the #1 play, or of every play tied for #1. */
  topPicks: ReadonlySet<number>;
  tied?: boolean;
  /** Number shown on the first row, e.g. 2 when #1 is shown separately. */
  startRank?: number;
}) {
  if (plays.length === 0) return null;
  return (
    <ol className={styles.plays} aria-label="Ranked plays">
      {plays.map((play, i) => {
        const top = topPicks.has(i);
        return (
          <li className={top ? `${styles.play} topPickRow` : styles.play} key={`${play.playType}-${i}`}>
            <span className={styles.rank}>{i + startRank}</span>
            <div>
              {i === 0 && startRank === 1 ? (
                <TopPickCall className={styles.call} rows={plays.map((p) => ({ playType: p.playType }))} current={current} />
              ) : null}
              <div className={styles.playName}>
                {play.playType}
                {top ? <TopPickBadge tied={tied} /> : null}
              </div>
              {play.shotZone ? <div className={styles.zone}>Shot zone: {play.shotZone}</div> : null}
              {play.shots && play.shots.length ? (
                <div className={styles.shots} data-testid="best-shots">
                  Best shots:{" "}
                  {play.shots.map((shot, j) => (
                    <span key={`${shot.shot_type}-${shot.points}`} className={j === 0 ? styles.bestShot : styles.shot}>{shotLabel(shot)}</span>
                  ))}
                </div>
              ) : null}
              <PlaytypeAnimation playType={play.playType} />
            </div>
            <div className={styles.ppp}>
              {Number.isFinite(play.ppp) ? play.ppp.toFixed(2) : "—"}
              <span className={styles.pppLabel}>expected PPP</span>
              {Number.isFinite(play.edge) ? <EdgeLine play={play} /> : null}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
