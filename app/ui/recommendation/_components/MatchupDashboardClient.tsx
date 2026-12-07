// Coach dashboard for comparing historical play types across teams and seasons.

"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { fetchMetaOptions, type MetaOptions } from "../../../services/recommendation";
import { fetchPlaytypeDashboard } from "../../../services/playtype-dashboard";
import { DashboardRequest, emptyDashboard, selectDashboard, withRequestDeadline, type DashboardState } from "../../../infrastructure/playtype-dashboard";
import { playtypeName, type DashboardFilters, type PlaytypeDashboard } from "../../../domain/playtype-dashboard";
import { UsageEfficiencyChart, OpponentDefenseChart, signed } from "./PlaytypeCharts";
import CoachPageHelp from "../../_shared/components/CoachPageHelp";
import LeagueComparisonPanel from "./LeagueComparisonPanel";
import SeasonTrendPanel from "./SeasonTrendPanel";
import TeamComparisonPanel from "./TeamComparisonPanel";
import PossessionOutcomesPanel from "./PossessionOutcomesPanel";
import UsageReadout from "./UsageReadout";
import styles from "./matchup-dashboard.module.css";
import { useAccountTeam } from "../../_shared/useAccountTeam";

type View = "usage" | "defense";
/** Fixed rule instead of a cutoff menu: fewer possessions than this are marked as a small sample. */
export const SAMPLE_CUTOFF = 20;
/** Green when a value is good for us, red when it is not. */
const good = { background: "#e8f6ec", color: "#166534" };
const bad = { background: "#fdecec", color: "#991b1b" };
const integer = (n: number) => n.toLocaleString("en-US");

/** Use one response for the chart and its table so each numbered point can be traced to the same play. */
export function DashboardResults({ data, view }: { data: PlaytypeDashboard; view: View }) {
  const { filters, usage_efficiency: usage, opponent_defense: defense } = data;
  const weakSpots = defense.rows.filter(r => r.weak_spot_rank !== null);
  return <>
    {view === "usage" ? <section className={styles.card} aria-labelledby="usage-title">
      <div className={styles.sectionHeading}>
        <div><h2 id="usage-title">How {filters.our} uses each play type</h2><p>Compare usage and points per possession with the league for the same play type.</p></div>
        <span className={styles.pill}>{integer(usage.total_possessions)} recorded possessions</span>
      </div>
      {usage.rows.length === 0 ? <p role="status">No offensive play-type data is available for this selection.</p> : <>
        <div className={styles.chart}><UsageEfficiencyChart rows={usage.rows} /></div>
        <p className={styles.note}>Each numbered dot is a play type. Up means {filters.our} scores more than the league on it; right means {filters.our} runs it more often. Hollow dots have fewer than {integer(filters.min_poss)} possessions.</p>
        <UsageReadout key={`reading:${JSON.stringify(filters)}`} data={data} />
        <details className={styles.details}><summary>See every play’s numbers</summary><div className={styles.tableWrap}><table>
          <caption>{filters.our} usage and efficiency · {filters.season} regular season</caption>
          <thead><tr><th scope="col">Play type</th><th scope="col">Possessions</th><th scope="col">Usage</th><th scope="col">League usage</th><th scope="col">PPP</th><th scope="col">League PPP</th></tr></thead>
          <tbody>{usage.rows.map((r, i) => <tr key={r.play_type}>
            <th scope="row"><span className={styles.number}>{i + 1}</span>{playtypeName(r.play_type)}</th>
            <td>{integer(r.possessions)}</td><td>{r.usage_pct.toFixed(1)}%</td><td>{r.league_usage_pct.toFixed(1)}%</td>
            <td style={r.ppp > r.league_ppp ? good : r.ppp < r.league_ppp ? bad : undefined}>{r.ppp.toFixed(3)}</td><td>{r.league_ppp.toFixed(3)}</td>
          </tr>)}</tbody>
        </table></div>
        <p className={styles.note}>Green: {filters.our} scores more per possession than the league on this play. Red: fewer.</p></details>
      </>}
    </section> : <section className={styles.card} aria-labelledby="defense-title">
      <div className={styles.sectionHeading}>
        <div><h2 id="defense-title">Where {filters.opp} allows more points</h2><p>Ranked by allowed PPP above the league average for each play type.</p></div>
        <span className={styles.pill}>{data.coverage.defense_types} tracked play types</span>
      </div>
      {defense.rows.length === 0 ? <p role="status">No defensive play-type data is available for this selection.</p> : <>
        <div className={styles.chart}><OpponentDefenseChart rows={defense.rows} /></div>
        <p className={styles.note}>Green bars: {filters.opp} gives up more points than the league on this play, so it is a chance for us. Red bars: {filters.opp} defends it better than the league. Dashed bars have fewer than {integer(filters.min_poss)} possessions.</p>
        {weakSpots.length ? <ol className={styles.weakSpots} aria-label="Supported defensive weak spots">
          {weakSpots.map(r => <li key={r.play_type}><span className={styles.kicker}>Area to review {r.weak_spot_rank}</span><strong>{playtypeName(r.play_type)}</strong>
            <span>{r.allowed_ppp_delta < .0005 ? <b>Close to the league rate</b> : <><b>{(100 * r.allowed_ppp_delta).toFixed(1)} more points allowed</b> per 100 of these possessions than the league</>}</span><small>{integer(r.possessions)} recorded possessions</small></li>)}
        </ol> : <p className={styles.notice} role="status">No above-league defensive weak spot meets this possession cutoff. The full profile is shown below.</p>}
        {weakSpots[0] ? <p className={styles.note}>Start by reviewing how {filters.opp} defends {playtypeName(weakSpots[0].play_type).toLowerCase()}. They allowed {(100 * weakSpots[0].allowed_ppp).toFixed(1)} points per 100 of those possessions; the league allowed {(100 * weakSpots[0].league_allowed_ppp).toFixed(1)}. Check the film for openings your players can actually use.</p> : null}
        <details className={styles.details}><summary>See defensive totals and rates</summary><div className={styles.tableWrap}><table>
          <caption>{filters.opp} defensive profile · {filters.season} regular season</caption>
          <thead><tr><th scope="col">Play type</th><th scope="col">Possessions</th><th scope="col">Points allowed</th><th scope="col">Allowed PPP</th><th scope="col">League PPP</th><th scope="col">Difference</th></tr></thead>
          <tbody>{defense.rows.map(r => <tr key={r.play_type}><th scope="row">{playtypeName(r.play_type)}</th><td>{integer(r.possessions)}</td>
            <td>{integer(r.points_allowed)}</td><td>{r.allowed_ppp.toFixed(3)}</td><td>{r.league_allowed_ppp.toFixed(3)}</td>
            <td style={r.allowed_ppp_delta > 0 ? good : r.allowed_ppp_delta < 0 ? bad : undefined}>{signed(r.allowed_ppp_delta)}</td></tr>)}</tbody>
        </table></div></details>
      </>}
      {data.coverage.unavailable_defense_types.length > 0 && <p className={styles.notice}><strong>Defensive data unavailable:</strong> {data.coverage.unavailable_defense_types.map(playtypeName).join(", ")}. These categories are missing from the source, not zero.</p>}
    </section>}
    <details className={styles.details}><summary>How these comparisons work</summary>
      <p>PPP is total points divided by possessions. Usage is each play type’s share of the team’s recorded offensive play-type possessions. League values use the same season, side and play type, weighted by possessions.</p>
      <p>The chart subtracts the league value from the team value. Usage differences are percentage points; efficiency differences are points per possession. Plays with fewer than {integer(data.filters.min_poss)} possessions are marked as small samples; their totals are still shown.</p>
      <p>These are regular-season profiles, not results from games between these two teams or a forecast of their next matchup.</p>
      <p>Aggregation: <code>{data.aggregation_version}</code></p>
      {Object.entries(data.dataset_versions).map(([source, version]) => <p key={source}>Source version ({source}): <code>{version}</code></p>)}
    </details>
  </>;
}

/** Show a retry on a failed request and an empty message when the comparison has no data. */
export function DashboardResultState({ state, view, retry }: { state: DashboardState; view: View; retry: () => void }) {
  if (state.loading) return <div className={styles.card} role="status">Loading the selected teams’ regular-season profiles…</div>;
  if (state.error) return <div className={styles.card} role="alert"><h2>Comparison unavailable</h2><p>{state.error}</p><button className={styles.button} onClick={retry}>Try again</button></div>;
  return state.data ? <DashboardResults data={state.data} view={view} /> : <div className={styles.card} role="status">No comparison data is available.</div>;
}

/** Results follow the inputs: any change collapses the old result and loads the new one, so stale numbers are never shown. */
export default function MatchupDashboardClient() {
  const [meta, setMeta] = useState<MetaOptions | null>(null), [metaError, setMetaError] = useState("");
  const [metaAttempt, setMetaAttempt] = useState(0), [attempt, setAttempt] = useState(0);
  const [season, setSeason] = useState(""), [our, setOur] = useState(""), [opp, setOpp] = useState("");
  const minimum = SAMPLE_CUTOFF;
  const [view, setView] = useState<View | "league" | "trend" | "profiles" | "outcomes">("usage");
  const leagueView = view === "league", trendView = view === "trend", profilesView = view === "profiles";
  const outcomesView = view === "outcomes";
  const [playType, setPlayType] = useState("");
  const [leagueSide, setLeagueSide] = useState<"offense" | "defense">("offense");
  const [state, setState] = useState(emptyDashboard);
  const request = useRef<DashboardRequest | null>(null);
  if (!request.current) request.current = new DashboardRequest();

  type Shown = { view: typeof view; season: string; our: string; opp: string; minimum: number; playType: string; leagueSide: "offense" | "defense" };
  // SCRUM-842: the account team is the only input pre-filled, and only when blank.
  const accountTeam = useAccountTeam(meta?.teams);
  useEffect(() => {
    if (accountTeam) setOur((prev) => prev || accountTeam);
  }, [accountTeam]);
  // Inputs each view needs, named for the message shown while any are missing.
  const missing = [
    !trendView && !season ? "season" : "",
    !our ? (leagueView || trendView || outcomesView ? "team" : "our team") : "",
    trendView && !playType ? "play type" : "",
    !trendView && !leagueView && !outcomesView && !opp ? "opponent" : "",
  ].filter(Boolean);
  const sameTeams = !trendView && !leagueView && !outcomesView && Boolean(our && opp && our === opp);
  const ready = Boolean(meta) && missing.length === 0 && !sameTeams;
  const shownKey = ready ? JSON.stringify({ view, season, our, opp, minimum, playType, leagueSide }) : "";
  const shown = useMemo<Shown | null>(() => (shownKey ? JSON.parse(shownKey) : null), [shownKey]);
  const shownFilters = useMemo<DashboardFilters | null>(
    () => (shown ? { season: shown.season, our: shown.our, opp: shown.opp, min_poss: shown.minimum } : null),
    [shown],
  );
  const shownTable = Boolean(shown && !["league", "trend", "profiles", "outcomes"].includes(shown.view));

  useEffect(() => {
    let active = true;
    setMetaError("");
    void withRequestDeadline(fetchMetaOptions(), "Team choices took too long to load.").then(result => {
      if (!active) return;
      if (result._fallback || !result.seasons?.length || !result.teams?.length) throw new Error("Team and season choices are unavailable. Please try again.");
      // SCRUM-841: nothing is pre-selected; the coach chooses every input.
      setMeta(result);
    }).catch(() => { if (active) setMetaError("Team and season choices are unavailable. Please try again."); });
    return () => { active = false; };
  }, [metaAttempt]);

  useEffect(() => {
    const current = request.current!;
    if (shownTable && shownFilters) void current.run(shownFilters, fetchPlaytypeDashboard, setState);
    else { current.cancel(); setState(emptyDashboard()); }
    return () => current.cancel();
  }, [shownFilters, shownTable, attempt]);

  return <div className={styles.page}>
    <header className={styles.header}><div><span className={styles.kicker}>Coach workspace · Regular season</span>
      <h1>Matchup dashboard</h1>
      <CoachPageHelp>Choose a season, your team and an opponent. Compare the plays you run with the ones their defense struggles to stop, then pick one to practise.</CoachPageHelp>
    </div>
    </header>
    {metaError ? <div className={styles.card} role="alert"><p>{metaError}</p><button className={styles.button} onClick={() => setMetaAttempt(x => x + 1)}>Retry team list</button></div>
      : !meta ? <div className={styles.card} role="status">Loading teams and seasons…</div> : <>
        <div className={styles.tabs} role="group" aria-label="Choose comparison">
          <button aria-pressed={view === "usage"} onClick={() => setView("usage")}>Our plays vs the league</button>
          <button aria-pressed={view === "defense"} onClick={() => setView("defense")}>Their weak spots</button>
          <button aria-pressed={leagueView} onClick={() => setView("league")}>Shooting and turnovers vs the league</button>
          <button aria-pressed={trendView} onClick={() => setView("trend")}>One play over the seasons</button>
          <button aria-pressed={profilesView} onClick={() => setView("profiles")}>Us vs them</button>
          <button aria-pressed={outcomesView} onClick={() => setView("outcomes")}>How our possessions end</button>
        </div>
        <div className={styles.filters}>
          {!trendView && <label>Season<select value={season} onChange={e => setSeason(e.target.value)}><option value="" disabled>Choose a season</option>{meta.seasons.map(s => <option key={s}>{s}</option>)}</select></label>}
          <label>{leagueView || trendView || outcomesView ? "Team" : "Our team"}<select value={our} onChange={e => setOur(e.target.value)}><option value="" disabled>Choose a team</option>{meta.teams.map(t => <option key={t} value={t}>{t}{meta.teamNames?.[t] ? ` · ${meta.teamNames[t]}` : ""}</option>)}</select></label>
          {trendView ? <label>Play type<select value={playType} onChange={e => setPlayType(e.target.value)}>
            <option value="" disabled>Choose a play type</option>{meta.playTypes?.map(p => <option key={p} value={p}>{playtypeName(p)}</option>)}</select></label>
            : leagueView ? <label>Side<select value={leagueSide} onChange={e => setLeagueSide(e.target.value as "offense" | "defense")}>
            <option value="offense">Offense</option><option value="defense">Defense</option></select></label>
            : !outcomesView ? <label>Opponent<select value={opp} onChange={e => setOpp(e.target.value)}><option value="" disabled>Choose an opponent</option>{meta.teams.map(t => <option key={t} value={t}>{t}{meta.teamNames?.[t] ? ` · ${meta.teamNames[t]}` : ""}</option>)}</select></label> : null}
        </div>
        {!shown ? <div className={`${styles.card} ${styles.prompt}`} role="status" data-testid="dashboard-prompt">
            {sameTeams ? "Choose two different teams." : `Missing input: choose ${missing.join(", ")} to see results.`}
          </div>
          : <div key={shownKey} className={styles.results}>
          <p className={styles.scope}>{shown.view === "trend" ? `All available regular seasons · ${shown.our} offense` : `${shown.season} regular season · ${shown.view === "league" ? `${shown.our} ${shown.leagueSide} vs league` : shown.view === "outcomes" ? `${shown.our} offense` : `${shown.our} vs ${shown.opp}`}`} · Historical profiles</p>
          {shown.season === "2026-27" && shown.view !== "trend" ? <p className={styles.notice}>2026–27 is a partial-season snapshot. Some play types are missing, and the rates can change as more games are added.</p> : null}
          {shown.view === "trend" ? <SeasonTrendPanel filters={{ team: shown.our, play_type: shown.playType }} minimum={shown.minimum} />
          : shown.view === "league" ? <LeagueComparisonPanel filters={{ season: shown.season, team: shown.our, side: shown.leagueSide }} minimum={shown.minimum} />
          : shown.view === "outcomes" ? <PossessionOutcomesPanel filters={{ season: shown.season, team: shown.our }} minimum={shown.minimum} />
          : shown.view === "profiles" ? <>
            <button className={styles.button} type="button" onClick={() => { setOur(shown.opp); setOpp(shown.our); }}>Swap teams</button>
            <TeamComparisonPanel filters={{ season: shown.season, team: shown.our, opponent: shown.opp }} minimum={shown.minimum} />
          </>
          : <DashboardResultState state={selectDashboard(state, shownFilters!)} view={shown.view as View} retry={() => setAttempt(x => x + 1)} />}
          <p className={styles.note}>Source: NBA/Synergy regular-season play types. Plays with fewer than {integer(minimum)} possessions are marked as small samples. These views compare season profiles, not only games between the selected teams.</p>
          </div>}
      </>}
  </div>;
}
