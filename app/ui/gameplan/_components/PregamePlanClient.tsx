// Pre-game plan for one matchup: what to run, where they are weak, what they run,
// how our possessions end and where our players score. Built to be printed.

"use client";

import React, { useEffect, useMemo, useState } from "react";
import styles from "./PregamePlan.module.css";
import CoachPageHelp from "../../_shared/components/CoachPageHelp";
import SeasonMultiSelect from "../../_shared/components/SeasonMultiSelect";
import PlayerMadeShotsPanel from "../../recommendation/_components/PlayerMadeShotsPanel";
import { contextRank, fetchMetaOptions, recommendationSeasonsOf, type MetaOptions } from "../../../services/recommendation";
import { fetchPlaytypeDashboard } from "../../../infrastructure/playtype-dashboard";
import { fetchPossessionOutcomes } from "../../../infrastructure/possession-outcomes";
import { fetchTeamComparison } from "../../../infrastructure/team-comparison";
import { parseSeasonSelection, seasonSelectionLabel } from "../../../domain/season-selection";
import { playtypeName, type PlaytypeDashboard } from "../../../domain/playtype-dashboard";
import type { PossessionOutcomes } from "../../../domain/possession-outcomes";
import type { TeamComparison } from "../../../domain/team-comparison";
import { coachingCuesFor, counterPlanFor } from "../../../domain/coaching-knowledge";
import { useAccountTeam } from "../../_shared/useAccountTeam";

/** Pre-game rankings use a neutral situation (Q2, 6:00, tied), where the shot model leaves Stage 1 unchanged. */
export const PREGAME_SITUATION = { margin: 0, period: 2, timeRemaining: 360 } as const;
const PLAYS = 5;
const MIN_POSS = 20;

type Ranked = Awaited<ReturnType<typeof contextRank>>[number];
type Plan = {
  key: string; seasons: string; profileSeason: string; our: string; opp: string; focus: number;
  plays: Ranked[];
  dashboard: PlaytypeDashboard | null;
  ourDefense: PlaytypeDashboard | null;
  outcomes: PossessionOutcomes | null;
  profiles: TeamComparison | null;
  createdAt: string;
};

const pts = (ppp: number | null | undefined) => (ppp == null || !Number.isFinite(ppp) ? "—" : (ppp * 100).toFixed(1));
const pct = (x: number | null | undefined) => (x == null || !Number.isFinite(x) ? "—" : `${(x * 100).toFixed(1)}%`);

/** Plain-English focus label for the offence/defence slider. */
export function focusLabel(focus: number): string {
  if (focus <= 35) return "Offence first: our strengths drive the plan";
  if (focus >= 65) return "Defence first: their weak spots drive the plan";
  return "Balanced: our strengths and their weak spots count equally";
}

export default function PregamePlanClient() {
  const [meta, setMeta] = useState<MetaOptions | null>(null);
  const [metaError, setMetaError] = useState("");
  const [season, setSeason] = useState("");
  const [our, setOur] = useState("");
  const [opp, setOpp] = useState("");
  const [focus, setFocus] = useState(50);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notes, setNotes] = useState("");

  useEffect(() => {
    let active = true;
    fetchMetaOptions().then((m) => { if (active) setMeta(m); })
      .catch(() => { if (active) setMetaError("Team and season choices are unavailable. Refresh to try again."); });
    return () => { active = false; };
  }, []);

  const accountTeam = useAccountTeam(meta?.teams);
  useEffect(() => { if (accountTeam) setOur((prev) => prev || accountTeam); }, [accountTeam]);

  const seasons = useMemo(() => (meta ? recommendationSeasonsOf(meta) : []), [meta]);
  const missing = [!parseSeasonSelection(season).length ? "season" : "", !our ? "our team" : "", !opp ? "opponent" : ""].filter(Boolean);
  const sameTeams = Boolean(our && opp && our === opp);
  const key = JSON.stringify({ season, our, opp, focus });
  const current = plan?.key === key;

  async function generate() {
    if (missing.length || sameTeams) return;
    setLoading(true);
    setError("");
    const chosen = parseSeasonSelection(season);
    const sorted = [...chosen].sort();
    const profileSeason = sorted[sorted.length - 1];
    const wOff = Number((1 - focus / 100).toFixed(2));
    const quiet = <T,>(p: Promise<T>) => p.catch(() => null);
    try {
      const [plays, dashboard, ourDefense, outcomes, profiles] = await Promise.all([
        contextRank({ season, our, opp, ...PREGAME_SITUATION, k: PLAYS, wOff }),
        quiet(fetchPlaytypeDashboard({ season: profileSeason, our, opp, min_poss: MIN_POSS })),
        quiet(fetchPlaytypeDashboard({ season: profileSeason, our: opp, opp: our, min_poss: MIN_POSS })),
        quiet(fetchPossessionOutcomes({ season: profileSeason, team: our })),
        quiet(fetchTeamComparison({ season: profileSeason, team: our, opponent: opp })),
      ]);
      setPlan({ key, seasons: season, profileSeason, our, opp, focus, plays: Array.isArray(plays) ? plays : [],
        dashboard, ourDefense, outcomes, profiles, createdAt: new Date().toLocaleDateString() });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not build the plan. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  const teamLabel = (t: string) => `${t}${meta?.teamNames?.[t] ? ` · ${meta.teamNames[t]}` : ""}`;

  return (
    <div className={styles.page}>
      <header className={`${styles.hero} ${styles.noPrint}`}>
        <p className={styles.eyebrow}>Coach workspace · Pre-game</p>
        <h1>Build your pre-game plan</h1>
        <CoachPageHelp>Choose your team and opponent to see which plays to practise and where their defense gives up points.</CoachPageHelp>
      </header>

      <section className={`${styles.inputs} ${styles.noPrint}`}>
        {metaError ? <p className={styles.warn}>{metaError}</p> : null}
        <SeasonMultiSelect seasons={seasons} value={season} onChange={setSeason} />
        <div className={styles.row}>
          <label>Our team
            <select value={our} onChange={(e) => setOur(e.target.value)}>
              <option value="" disabled>Choose our team</option>
              {(meta?.teams ?? []).map((t) => <option key={t} value={t}>{teamLabel(t)}</option>)}
            </select>
          </label>
          <label>Opponent
            <select value={opp} onChange={(e) => setOpp(e.target.value)}>
              <option value="" disabled>Choose an opponent</option>
              {(meta?.teams ?? []).map((t) => <option key={t} value={t} disabled={t === our}>{teamLabel(t)}</option>)}
            </select>
          </label>
          <label className={styles.focus}>Focus
            <input type="range" min={0} max={100} step={5} value={focus} aria-label="Offence or defence focus" onChange={(e) => setFocus(Number(e.target.value))} />
            <span className={styles.ends}><span>Offence</span><span>Defence</span></span>
            <small>{focusLabel(focus)}</small>
          </label>
        </div>
        <div className={styles.actions}>
          <button className={styles.primary} type="button" onClick={generate} disabled={loading || missing.length > 0 || sameTeams}>
            {loading ? "Building…" : "Generate gameplan"}
          </button>
          {plan && current ? <button className={styles.ghost} type="button" onClick={() => window.print()}>Print / Save PDF</button> : null}
          {missing.length ? <span className={styles.missing} role="status" data-testid="missing-inputs">Missing input: choose {missing.join(", ")}.</span>
            : sameTeams ? <span className={styles.missing} role="status">Choose two different teams.</span>
            : plan && !current ? <span className={styles.missing} role="status">Inputs changed. Generate the plan again.</span> : null}
        </div>
        {error ? <p className={styles.warn} role="alert">{error}</p> : null}
      </section>

      {plan && current ? <PlanSheet plan={plan} notes={notes} setNotes={setNotes} /> : !loading ? (
        <p className={`${styles.empty} ${styles.noPrint}`}>Choose the seasons and the matchup, then select <b>Generate gameplan</b>.</p>
      ) : null}
    </div>
  );
}

/** The printable plan. */
export function PlanSheet({ plan, notes, setNotes }: { plan: Plan; notes: string; setNotes(v: string): void }) {
  const { our, opp, dashboard, ourDefense, outcomes, profiles } = plan;
  const weakSpots = (dashboard?.opponent_defense.rows ?? []).filter((r) => r.sample_ok && r.allowed_ppp_delta > 0)
    .sort((a, b) => b.allowed_ppp_delta - a.allowed_ppp_delta).slice(0, 3);
  const strengths = (dashboard?.usage_efficiency.rows ?? []).filter((r) => r.sample_ok)
    .sort((a, b) => b.ppp_delta - a.ppp_delta).slice(0, 3);
  const theirGoTo = (profiles?.rows ?? []).filter((r) => r.opponent && (r.opponent.possessions ?? 0) >= MIN_POSS && r.play_type !== "Misc")
    .sort((a, b) => (b.opponent!.usage_pct ?? 0) - (a.opponent!.usage_pct ?? 0)).slice(0, 3);
  const ourDef = new Map((ourDefense?.opponent_defense.rows ?? []).map((r) => [r.play_type, r]));
  const outcomeFor = new Map((outcomes?.rows ?? []).map((r) => [r.play_type, r]));

  return (
    <article className={styles.sheet} data-testid="pregame-plan">
      <header className={styles.sheetHead}>
        <div>
          <p className={styles.eyebrow}>Pre-game plan</p>
          <h2>{our} vs {opp}</h2>
          <p className={styles.muted}>Plays ranked from {seasonSelectionLabel(plan.seasons)} · profiles from {plan.profileSeason} regular season · {focusLabel(plan.focus)} · {plan.createdAt}</p>
        </div>
      </header>

      <section className={styles.block}>
        <h3>1. Plays to run</h3>
        <p className={styles.muted}>Ranked by the ML model&apos;s expected points per possession for this matchup.</p>
        <ol className={styles.plays}>
          {plan.plays.map((p, i) => {
            const out = outcomeFor.get(p.playType);
            const counters = counterPlanFor(p.playType);
            return (
              <li key={p.playType} className={styles.play}>
                <div className={styles.playHead}>
                  <span className={styles.rank}>{i + 1}</span>
                  <strong>{playtypeName(p.playType)}</strong>
                  <span className={styles.ppp}>{p.finalPPP.toFixed(2)} PPP <small>({p.edge >= 0 ? "+" : ""}{p.edge.toFixed(2)} vs league)</small></span>
                </div>
                {p.shotOptions?.length ? <p className={styles.line}><b>Look for:</b> {p.shotOptions.map((s) => `${s.shot_type} (${s.points})`).join(", ")}</p> : null}
                {out ? <p className={styles.line}><b>How it ends for {our}:</b> scores on {pct(out.rates.scoring.value)} · turnovers {pct(out.rates.turnover.value)} · free throws {pct(out.rates.free_throw.value)}</p> : null}
                <p className={styles.line}><b>Keys:</b> {coachingCuesFor(p.playType).slice(0, 2).join(" ")}</p>
                <p className={styles.line}><b>Counters:</b> {counters.map((c) => `${c.title} ${c.cues[0]}`).join(" · ")}</p>
              </li>
            );
          })}
        </ol>
      </section>

      <div className={styles.twoCol}>
        <section className={styles.block}>
          <h3>2. Where {opp} is weak</h3>
          {weakSpots.length ? <ul className={styles.list}>{weakSpots.map((r) => (
            <li key={r.play_type}><strong>{playtypeName(r.play_type)}</strong>: they give up {pts(r.allowed_ppp)} points per 100 plays (league {pts(r.league_allowed_ppp)}).</li>
          ))}</ul> : !dashboard ? <p className={styles.warn}>Could not load {opp}&apos;s defensive profile, so weak spots were not checked. Generate the plan again to retry.</p>
            : <p className={styles.muted}>No play type where they give up more than the league with enough possessions.</p>}
        </section>

        <section className={styles.block}>
          <h3>3. Where {our} scores best</h3>
          {strengths.length ? <ul className={styles.list}>{strengths.map((r) => (
            <li key={r.play_type}><strong>{playtypeName(r.play_type)}</strong>: {pts(r.ppp)} points per 100 plays (league {pts(r.league_ppp)}), {r.usage_pct.toFixed(1)}% of our plays.</li>
          ))}</ul> : !dashboard ? <p className={styles.warn}>Could not load our usage and efficiency. Generate the plan again to retry.</p>
            : <p className={styles.muted}>Usage and efficiency data are unavailable for this season.</p>}
        </section>
      </div>

      <section className={`${styles.block} ${styles.defence}`}>
        <h3>4. Defence: what {opp} likes to run</h3>
        {theirGoTo.length ? <ul className={styles.list}>{theirGoTo.map((r) => {
          const d = ourDef.get(r.play_type);
          return <li key={r.play_type}><strong>{playtypeName(r.play_type)}</strong>: {r.opponent!.usage_pct?.toFixed(1)}% of their plays, {pts(r.opponent!.ppp)} points per 100.
            {d ? ` We allow ${pts(d.allowed_ppp)} per 100 on it (league ${pts(d.league_allowed_ppp)})${d.allowed_ppp_delta > 0 ? " — a spot to prepare for." : "."}` : ""}</li>;
        })}</ul> : !profiles ? <p className={styles.warn}>Could not load {opp}&apos;s play mix. Generate the plan again to retry.</p>
          : <p className={styles.muted}>Their play mix is unavailable for this season.</p>}
      </section>

      <section className={`${styles.block} ${styles.heatmap}`}>
        <h3>5. Where our players score against {opp}</h3>
        <PlayerMadeShotsPanel our={our} opp={opp} />
      </section>

      <section className={`${styles.block} ${styles.notesBlock}`}>
        <h3>6. Coach&apos;s notes</h3>
        <textarea className={styles.notes} aria-label="Coach notes" placeholder="Matchups, rotations, reminders…" value={notes} onChange={(e) => setNotes(e.target.value)} />
        <div className={styles.printNotes}>{notes}</div>
      </section>

      <p className={styles.footnote}>Season profiles and model estimates, not a prediction of this game. Plays with fewer than {MIN_POSS} possessions are left out of the lists.</p>
    </article>
  );
}
