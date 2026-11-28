"""Train the Stage 2 shot-context model and save its lookup table and metrics (SCRUM-988).

Run from backend/:  python data/etl/build_context_shot_model.py

Training seasons are the completed seasons before the test season. The test
season is held out completely. A season in progress is scored too, but only as
an extra check. Outputs:
  data/context_model/shot_context_grid.parquet   expected points per shot class on a grid of situations
  data/context_model/play_type_shot_mix.csv      shot-class weights per play type
  ../docs/model/context-shot-model-metrics.json  holdout accuracy of the model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from domain.baseline_recommendation.baseline_recommender import prepare_baseline_tables  # noqa: E402
from domain.baseline_recommendation.season_scope import in_progress_season  # noqa: E402
from domain.context_ml_recommendation.shot_context import (  # noqa: E402
    ALL_SHOT_TYPES,
    GRID_CLOCK_OT,
    GRID_CLOCK_REG,
    GRID_MARGIN,
    play_type_shot_mix,
    shot_class,
)

SHOTS = BACKEND / "data" / "pbp" / "shots_clean.parquet"
SYNERGY = BACKEND / "data" / "synergy_playtypes_2019_2025_players.csv"
OUT_DIR = BACKEND / "data" / "context_model"
METRICS = BACKEND.parent / "docs" / "model" / "context-shot-model-metrics.json"
# The API ships with backend/ only, so it reads its own copy of the metrics.
API_METRICS = OUT_DIR / "holdout_metrics.json"
BOOTSTRAP_ROUNDS = 500
FEATURES = ["SHOT_TYPE", "ZONE", "DIST", "ANGLE", "PERIOD_C", "CLOCK_SEC", "MARGIN_C", "HOME", "GAME_SEC_LEFT"]
SHOT_ONLY = ["SHOT_TYPE", "ZONE", "DIST", "ANGLE", "HOME"]
SAMPLE_PER_CLASS = 300
SEED = 0


def prepare(shots: pd.DataFrame) -> pd.DataFrame:
    """Keep known shot types and zones and add the model features."""
    d = shots[shots["SHOT_TYPE"].isin(ALL_SHOT_TYPES) & shots["ZONE"].ne("unknown")].copy()
    d["THREE"] = d["ZONE"].isin(["arc3", "corner3"])
    d["SHOT_VALUE"] = np.where(d["THREE"], 3.0, 2.0)
    return add_context(d)


def add_context(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["PERIOD_C"] = d["PERIOD"].clip(upper=5)
    d["GAME_SEC_LEFT"] = np.where(d["PERIOD"] <= 4, (4 - d["PERIOD"]) * 720 + d["CLOCK_SEC"], d["CLOCK_SEC"])
    d["MARGIN_C"] = d["MARGIN"].clip(-25, 25)
    d["HOME"] = d["HOME_FLAG"].astype(int)
    return d


def matrix(d: pd.DataFrame, cols) -> pd.DataFrame:
    x = d[cols].copy()
    for c in ("SHOT_TYPE", "ZONE"):
        if c in x:
            x[c] = pd.Categorical(x[c], categories=sorted(CATEGORIES[c]))
    return x


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                          categorical_features="from_dtype", random_state=SEED)


def scores(y, p) -> dict:
    return {"shots": int(len(y)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None}


def subsets(d: pd.DataFrame) -> dict:
    late = (d["PERIOD"] >= 4) & (d["CLOCK_SEC"] <= 300)
    return {
        "all": np.ones(len(d), bool),
        "clutch (Q4/OT, last 5 min, within 5)": (late & d["MARGIN"].abs().le(5)).to_numpy(),
        "last 2 min, trailing": ((d["PERIOD"] >= 4) & (d["CLOCK_SEC"] <= 120) & d["MARGIN"].lt(0)).to_numpy(),
    }


def log_loss_gain_interval(y, p_base, p_model, games, rounds: int = BOOTSTRAP_ROUNDS) -> dict:
    """Log-loss improvement of p_model over p_base, with a 95% interval from resampling whole games."""
    eps = 1e-15
    def per_shot(p):
        p = np.clip(p, eps, 1 - eps)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    gain = pd.Series(per_shot(p_base) - per_shot(p_model)).groupby(games).agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(gain), size=(rounds, len(gain)))
    sums, sizes = gain["sum"].to_numpy(), gain["size"].to_numpy()
    boot = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(sums.sum() / sizes.sum()), "ci95": [float(low), float(high)],
            "games": int(len(gain)), "rounds": rounds}


def evaluate(name: str, d: pd.DataFrame, full, shot_only, base_rate: float) -> dict:
    y = d["MADE"].to_numpy()
    p_full = full.predict_proba(matrix(d, FEATURES))[:, 1]
    p_shot = shot_only.predict_proba(matrix(d, SHOT_ONLY))[:, 1]
    out = {"season": name, "subsets": {}}
    for label, mask in subsets(d).items():
        if mask.sum() < 200:
            continue
        out["subsets"][label] = {
            "overall make rate (no model)": scores(y[mask], np.full(mask.sum(), base_rate)),
            "shot only (no game context)": scores(y[mask], p_shot[mask]),
            "shot + game context (Stage 2)": scores(y[mask], p_full[mask]),
            # Positive means game context lowers log loss; the interval resamples whole games.
            "log_loss_gain_from_context": log_loss_gain_interval(
                y[mask], p_shot[mask], p_full[mask], d["GAME_ID"].to_numpy()[mask]
            ),
        }
    bins = pd.cut(p_full, np.linspace(0, 1, 11))
    cal = pd.DataFrame({"pred": p_full, "made": y, "bin": bins}).groupby("bin", observed=True)
    out["calibration"] = [{"bin": str(b), "predicted": float(g["pred"].mean()), "observed": float(g["made"].mean()),
                           "shots": int(len(g))} for b, g in cal]
    # Context effect check: observed vs predicted points per shot by situation.
    pts = d["SHOT_VALUE"].to_numpy() * y
    pred_pts = d["SHOT_VALUE"].to_numpy() * p_full
    situations = {
        "Q1-Q3": d["PERIOD"].le(3).to_numpy(),
        "Q4/OT, more than 2 min left": ((d["PERIOD"] >= 4) & (d["CLOCK_SEC"] > 120)).to_numpy(),
        "last 2 min, trailing 1-3": ((d["PERIOD"] >= 4) & (d["CLOCK_SEC"] <= 120) & d["MARGIN"].between(-3, -1)).to_numpy(),
        "last 2 min, tied": ((d["PERIOD"] >= 4) & (d["CLOCK_SEC"] <= 120) & d["MARGIN"].eq(0)).to_numpy(),
        "last 2 min, leading 1-3": ((d["PERIOD"] >= 4) & (d["CLOCK_SEC"] <= 120) & d["MARGIN"].between(1, 3)).to_numpy(),
        "last 24 s of a period": d["CLOCK_SEC"].le(24).to_numpy(),
    }
    out["points_per_shot_by_situation"] = [
        {"situation": k, "shots": int(m.sum()), "observed": float(pts[m].mean()), "predicted": float(pred_pts[m].mean())}
        for k, m in situations.items() if m.sum() >= 200
    ]
    return out


def grid(full, train: pd.DataFrame) -> pd.DataFrame:
    """Expected points and make probability per shot class on the situation grid, plus each class's average."""
    rng = np.random.default_rng(SEED)
    samples = []
    for (shot_type, three), g in train[train["PERIOD"].le(3)].groupby(["SHOT_TYPE", "THREE"]):
        if len(g) < 200:
            continue
        take = g.iloc[rng.choice(len(g), min(SAMPLE_PER_CLASS, len(g)), replace=False)]
        samples.append(take.assign(SHOT_CLASS=shot_class(shot_type, three)))
    sample = pd.concat(samples, ignore_index=True)
    rows = []
    # Reference: each class over the situations its shots were actually taken in (PERIOD 0 marks it).
    for cls, g in train.assign(SHOT_CLASS=[shot_class(t, h) for t, h in zip(train["SHOT_TYPE"], train["THREE"])]).groupby("SHOT_CLASS"):
        if cls not in set(sample["SHOT_CLASS"]):
            continue
        g = g.sample(min(len(g), 20000), random_state=SEED)
        p = full.predict_proba(matrix(g, FEATURES))[:, 1]
        rows.append({"PERIOD": 0, "CLOCK_SEC": 0, "MARGIN": 0, "SHOT_CLASS": cls,
                     "P_MAKE": float(p.mean()), "EP": float((p * g["SHOT_VALUE"]).mean())})
    contexts = [(p, c, m) for p in (1, 2, 3, 4) for c in GRID_CLOCK_REG for m in GRID_MARGIN]
    contexts += [(5, c, m) for c in GRID_CLOCK_OT for m in GRID_MARGIN]
    n = len(sample)
    for start in range(0, len(contexts), 200):
        chunk = contexts[start:start + 200]
        block = pd.concat([sample] * len(chunk), ignore_index=True)
        block["PERIOD"] = np.repeat([c[0] for c in chunk], n)
        block["CLOCK_SEC"] = np.repeat([c[1] for c in chunk], n)
        block["MARGIN"] = np.repeat([c[2] for c in chunk], n)
        block = add_context(block)
        p = full.predict_proba(matrix(block, FEATURES))[:, 1]
        block["P_MAKE"] = p
        block["EP"] = p * block["SHOT_VALUE"]
        agg = block.groupby(["PERIOD", "CLOCK_SEC", "MARGIN", "SHOT_CLASS"], as_index=False)[["P_MAKE", "EP"]].mean()
        rows.extend(agg.to_dict("records"))
    out = pd.DataFrame(rows)
    out[["PERIOD", "CLOCK_SEC", "MARGIN"]] = out[["PERIOD", "CLOCK_SEC", "MARGIN"]].astype(int)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", default="2025-26")
    parser.add_argument("--metrics-only", action="store_true", help="Retrain and score, but keep the saved grid.")
    args = parser.parse_args()
    t0 = time.time()
    d = prepare(pd.read_parquet(SHOTS))
    current = in_progress_season()
    seasons = sorted(d["SEASON_STR"].unique())
    train_seasons = [s for s in seasons if s < args.test_season and s != current]
    train = d[d["SEASON_STR"].isin(train_seasons)]
    test = d[d["SEASON_STR"].eq(args.test_season)]
    global CATEGORIES
    CATEGORIES = {"SHOT_TYPE": set(d["SHOT_TYPE"]), "ZONE": set(d["ZONE"])}
    y = train["MADE"].to_numpy()
    full = model().fit(matrix(train, FEATURES), y)
    shot_only = model().fit(matrix(train, SHOT_ONLY), y)
    base_rate = float(y.mean())
    report = {
        "model": "HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63)",
        "target": "shot made (1) or missed (0)",
        "features": FEATURES,
        "train_seasons": train_seasons,
        "test_season": args.test_season,
        "source_sha256": sha256(SHOTS),
        "holdout": evaluate(args.test_season, test, full, shot_only, base_rate),
    }
    if current and current in seasons:
        report["season_in_progress"] = evaluate(current, d[d["SEASON_STR"].eq(current)], full, shot_only, base_rate)
    # The saved table uses a model fitted on every completed season.
    completed = d[d["SEASON_STR"].ne(current)] if current else d
    report["lookup_table_trained_on"] = sorted(completed["SEASON_STR"].unique())
    if not args.metrics_only:
        final = model().fit(matrix(completed, FEATURES), completed["MADE"].to_numpy())
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        grid(final, completed).to_parquet(OUT_DIR / "shot_context_grid.parquet", index=False)
        team, _ = prepare_baseline_tables(pd.read_csv(SYNERGY))
        three_rate = float(completed.loc[completed["THREE"], "MADE"].mean())
        team = team[team["SEASON"].isin(report["lookup_table_trained_on"])]
        play_type_shot_mix(completed, team, three_rate).to_csv(OUT_DIR / "play_type_shot_mix.csv", index=False)
    report["seconds"] = round(time.time() - t0, 1)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(report, indent=2))
    API_METRICS.parent.mkdir(parents=True, exist_ok=True)
    API_METRICS.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["holdout"]["subsets"], indent=2))


CATEGORIES: dict = {}

if __name__ == "__main__":
    main()
