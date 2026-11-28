// app/domain/context-analysis.ts
//
// Domain Layer — Context Analysis subsystem
// Overlay computation: computeLateFactor, computeScoreFactors, categorizePlay, computeOverlay
// Client-side game-context scoring algorithm extracted from ContextPageClient.

export type ContextRow = {
  playType: string;
  finalPPP: number;
  /** finalPPP minus the league average for the play type (SCRUM-974). */
  edge?: number;
  /** League average PPP with the same offence/defence weights (SCRUM-974). */
  leagueRef?: number;
  mlPPP: number;
  baselinePPP: number;
  deltaPPP: number;
  contextLabel: string;
  rationale: string;
  /** Best shot zone for the play type, from the API (SCRUM-795). */
  shotZone?: string;
  /** Shot model's ratio of expected points in this situation to the play type's usual situations (SCRUM-988). */
  contextMult?: number;
  contextModelled?: boolean;
  /** Predicted made threes per possession in this situation. */
  threesPerPoss?: number | null;
  /** Condition the model answered, e.g. need a three; empty when none. */
  conditionsApplied?: string;
  /** Conditions recorded but not modelled. */
  conditionsNoted?: string;
  /** Best shots for this play in the situation, from the shot model (SCRUM-991). */
  shotOptions?: { shot_type: string; points: number; share: number; make_prob: number; expected_points: number; change_vs_usual: number }[];
  raw: Record<string, any>;
};

export type OverlayBreakdown = {
  overlayPPP: number;
  overlayEff: number;
  overlayQuick: number;
  overlayProtect: number;
  overlayType: number;
  lateFactor: number;
  trailingFactor: number;
  leadingFactor: number;
  varianceProxy: number;
};

/** Bound game-situation factors to the interval from zero to one. */
export function clamp01(x: number) {
  return Math.max(0, Math.min(1, x));
}

/** Increase the clock adjustment over the last three minutes, using different weights for early quarters, the fourth and overtime. */
export function computeLateFactor(period: number, timeRemainingSec: number) {
  const t = Number(timeRemainingSec);
  const p = Number(period);

  const timeLeft = Math.max(0, Math.min(720, Number.isFinite(t) ? t : 720));
  const lateRamp = clamp01((180 - timeLeft) / 180);

  if (p <= 3) return 0.10 + 0.15 * lateRamp;
  if (p === 4) return 0.25 + 0.75 * lateRamp;
  return 0.70 + 0.30 * lateRamp;
}

/** Scale a lead and a deficit separately. The effect stops increasing at a 15-point margin. */
export function computeScoreFactors(margin: number) {
  const m = Number(margin);
  const cap = 15;
  const trailing = clamp01((-m) / cap);
  const leading = clamp01(m / cap);
  return { trailing, leading };
}

/** Map a play label to overlapping pace and risk cues used by the context rules. */
export function categorizePlay(playType: string) {
  const s = (playType ?? "").toLowerCase();

  const quick =
    s.includes("transition") ||
    s.includes("spot up") ||
    s.includes("cut") ||
    s.includes("putback") ||
    s.includes("offensive rebound") ||
    s.includes("rim") ||
    s.includes("fast") ||
    s.includes("handoff");

  const safe =
    s.includes("pick and roll") ||
    s.includes("p&r") ||
    s.includes("spot up") ||
    s.includes("handoff") ||
    s.includes("off screen") ||
    s.includes("post up");

  const risky = s.includes("isolation") || s.includes("iso") || s.includes("transition");
  const slow = s.includes("post up") || s.includes("off screen") || s.includes("handoff");

  return { quick, safe, risky, slow };
}

/** Calculate the rule-based change in PPP from the clock, margin, play type and model scores. Return its components so the coach can inspect the adjustment. */
export function computeOverlay(
  row: ContextRow,
  meanMlPPP: number,
  period: number,
  timeRemaining: number,
  margin: number,
  strength: number
): OverlayBreakdown {
  const late = computeLateFactor(period, timeRemaining);
  const { trailing, leading } = computeScoreFactors(margin);

  const ml = Number(row.mlPPP);
  const base = Number(row.baselinePPP);

  const mlDiffFromMean = Number.isFinite(ml) && Number.isFinite(meanMlPPP) ? ml - meanMlPPP : 0;

  const varianceProxy = Math.abs((Number.isFinite(ml) ? ml : 0) - (Number.isFinite(base) ? base : 0));
  const { quick, safe, risky, slow } = categorizePlay(row.playType);

  const overlayEff =
    late *
    trailing *
    clamp01(Math.abs(mlDiffFromMean) / 0.25) *
    (mlDiffFromMean >= 0 ? 1 : -1) *
    0.020;

  const overlayQuick = quick ? late * trailing * 0.010 : 0;

  const overlayProtect =
    late *
    leading *
    (-0.018 * clamp01(varianceProxy / 0.25)) *
    (risky ? 1.2 : 1.0);

  let overlayType = 0;
  if (trailing > 0) overlayType += slow ? -(late * trailing) * 0.006 : 0;
  if (leading > 0) overlayType += safe ? (late * leading) * 0.006 : 0;

  const overlayPPP_raw = overlayEff + overlayQuick + overlayProtect + overlayType;

  const s = Math.max(0, Math.min(2, Number(strength)));
  const overlayPPP = overlayPPP_raw * s;

  return {
    overlayPPP,
    overlayEff: overlayEff * s,
    overlayQuick: overlayQuick * s,
    overlayProtect: overlayProtect * s,
    overlayType: overlayType * s,
    lateFactor: late,
    trailingFactor: trailing,
    leadingFactor: leading,
    varianceProxy,
  };
}

/**
 * One short reason a coach can read at a glance (SCRUM-795), e.g.
 * "+0.05 PPP vs season baseline (late & trailing)". Same wording the
 * retired Quick-Call screen used.
 */
export function contextReason(deltaPPP: number, contextLabel: string): string {
  if (!Number.isFinite(deltaPPP)) return "Highest expected points for this matchup";
  const rounded = deltaPPP.toFixed(2);
  const change = Number(rounded) === 0 ? "0.00" : `${deltaPPP > 0 ? "+" : ""}${rounded}`;
  const state = (contextLabel || "").split("|")[0].trim();
  const reason = `${change} PPP vs season baseline`;
  return state && state.toLowerCase() !== "normal context" ? `${reason} (${state.toLowerCase()})` : reason;
}
