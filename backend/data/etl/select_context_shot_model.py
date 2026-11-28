"""Choose the Context ML Stage 2 shot model and explain what drives it (SCRUM-991).

Run from backend/:  python data/etl/select_context_shot_model.py

1. Model selection. Every candidate is trained on the training seasons and
   compared on a separate validation season by log loss (lower is better);
   the best one is chosen there. Only then is each candidate scored once on the
   test season, which played no part in training or choosing.
2. Feature importance. For the chosen model, each input is shuffled on the test
   season and the rise in log loss is recorded (permutation importance): the
   bigger the rise, the more the model relies on that input.
3. Correlation. Each numeric input's correlation with made (1) or missed (0),
   and the make rate by shot type and zone, without any model.
Outputs docs/model/context-shot-model-selection.json and a copy for the API.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_context_shot_model as build  # noqa: E402

OUT = BACKEND.parent / "docs" / "model" / "context-shot-model-selection.json"
API_OUT = BACKEND / "data" / "context_model" / "model_selection.json"
TRAIN = ["2020-21", "2021-22", "2022-23", "2023-24"]
VALIDATION = "2024-25"
TEST = "2025-26"
SEED = 0
IMPORTANCE_SAMPLE = 120_000
IMPORTANCE_REPEATS = 3

SHOT = ["SHOT_TYPE", "ZONE", "DIST", "ANGLE", "HOME"]
CONTEXT = ["PERIOD_C", "CLOCK_SEC", "MARGIN_C", "GAME_SEC_LEFT"]
LABELS = {
    "SHOT_TYPE": "Shot type", "ZONE": "Court zone", "DIST": "Shot distance", "ANGLE": "Shot angle",
    "HOME": "Home team", "PERIOD_C": "Period", "CLOCK_SEC": "Seconds left in the period",
    "MARGIN_C": "Score margin", "GAME_SEC_LEFT": "Seconds left in the game",
}


def logistic(context: bool) -> Pipeline:
    parts = [("cat", OneHotEncoder(handle_unknown="ignore"), ["SHOT_TYPE", "ZONE"]),
             ("dist", SplineTransformer(n_knots=8, degree=3), ["DIST"]),
             ("num", StandardScaler(), ["ANGLE", "HOME"])]
    if context:
        parts += [("period", OneHotEncoder(handle_unknown="ignore"), ["PERIOD_C"]),
                  ("clock", SplineTransformer(n_knots=6, degree=3), ["CLOCK_SEC"]),
                  ("margin", SplineTransformer(n_knots=6, degree=3), ["MARGIN_C"]),
                  ("left", StandardScaler(), ["GAME_SEC_LEFT"])]
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", LogisticRegression(max_iter=3000))])


def forest() -> Pipeline:
    prep = ColumnTransformer([("cat", OrdinalEncoder(), ["SHOT_TYPE", "ZONE"])], remainder="passthrough")
    return Pipeline([("prep", prep), ("model", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=50, max_samples=0.25, n_jobs=-1, random_state=SEED))])


CANDIDATES = {
    # name: (builder, inputs, why it is a candidate)
    "Logistic regression, shot only": (lambda: logistic(False), SHOT,
        "Simple, explainable baseline: does the shot itself predict the outcome?"),
    "Logistic regression, shot + game context": (lambda: logistic(True), SHOT + CONTEXT,
        "Same explainable model with the game situation added, to test whether context helps on its own."),
    "Random forest, shot + game context": (forest, SHOT + CONTEXT,
        "Tree ensemble that finds interactions (e.g. distance x clock) without hand-made terms."),
    "Gradient boosting, shot only": (build.model, SHOT,
        "Strong tabular model without context, to measure what context adds to the same model."),
    "Gradient boosting, shot + game context": (build.model, SHOT + CONTEXT,
        "Strong tabular model with context; handles interactions and categories natively."),
}


def matrix(d: pd.DataFrame, cols) -> pd.DataFrame:
    return build.matrix(d, cols)


def score(y, p) -> dict:
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p))}


def permutation_importance(model, d: pd.DataFrame, cols, rng) -> list:
    y = d["MADE"].to_numpy()
    base = log_loss(y, model.predict_proba(matrix(d, cols))[:, 1], labels=[0, 1])
    rows = []
    for col in cols:
        rises = []
        for _ in range(IMPORTANCE_REPEATS):
            shuffled = d.copy()
            shuffled[col] = shuffled[col].to_numpy()[rng.permutation(len(shuffled))]
            p = model.predict_proba(matrix(shuffled, cols))[:, 1]
            rises.append(log_loss(y, p, labels=[0, 1]) - base)
        rows.append({"feature": col, "label": LABELS[col], "group": "game context" if col in CONTEXT else "shot",
                     "log_loss_rise": float(np.mean(rises)), "std": float(np.std(rises))})
    total = sum(max(r["log_loss_rise"], 0.0) for r in rows) or 1.0
    for r in rows:
        r["share"] = max(r["log_loss_rise"], 0.0) / total
    return sorted(rows, key=lambda r: r["log_loss_rise"], reverse=True)


def correlations(d: pd.DataFrame) -> dict:
    made = d["MADE"].astype(float)
    numeric = []
    for col in ["DIST", "ANGLE", "HOME", "PERIOD_C", "CLOCK_SEC", "MARGIN_C", "GAME_SEC_LEFT"]:
        numeric.append({"feature": col, "label": LABELS[col], "correlation": float(np.corrcoef(d[col].astype(float), made)[0, 1])})
    numeric.append({"feature": "ABS_MARGIN", "label": "Score margin (absolute)",
                    "correlation": float(np.corrcoef(d["MARGIN_C"].abs().astype(float), made)[0, 1])})
    numeric.sort(key=lambda r: abs(r["correlation"]), reverse=True)
    def rates(col):
        g = d.groupby(col)["MADE"].agg(["mean", "size"]).sort_values("mean", ascending=False)
        return [{"value": str(k), "make_rate": float(v["mean"]), "shots": int(v["size"])} for k, v in g.iterrows() if v["size"] >= 500]
    late = (d["PERIOD"] >= 4) & (d["CLOCK_SEC"] <= 120)
    situations = {"Q1-Q3": d["PERIOD"].le(3), "Q4/OT, more than 2 min left": (d["PERIOD"] >= 4) & (d["CLOCK_SEC"] > 120),
                  "last 2 min, trailing": late & d["MARGIN"].lt(0), "last 2 min, tied": late & d["MARGIN"].eq(0),
                  "last 2 min, leading": late & d["MARGIN"].gt(0), "last 24 s of a period": d["CLOCK_SEC"].le(24)}
    return {"numeric_point_biserial": numeric, "make_rate_by_shot_type": rates("SHOT_TYPE"),
            "make_rate_by_zone": rates("ZONE"),
            "make_rate_by_situation": [{"value": k, "make_rate": float(d.loc[m, "MADE"].mean()), "shots": int(m.sum())}
                                       for k, m in situations.items()]}


def main() -> None:
    t0 = time.time()
    d = build.prepare(pd.read_parquet(build.SHOTS))
    build.CATEGORIES = {"SHOT_TYPE": set(d["SHOT_TYPE"]), "ZONE": set(d["ZONE"])}
    train, val, test = (d[d["SEASON_STR"].isin(TRAIN)], d[d["SEASON_STR"].eq(VALIDATION)], d[d["SEASON_STR"].eq(TEST)])
    base_rate = float(train["MADE"].mean())
    results = [{"model": "Overall make rate (no model)", "inputs": [], "why": "Reference: every shot gets the average make rate.",
                "validation": score(val["MADE"], np.full(len(val), base_rate)), "fit_seconds": 0.0}]
    fitted = {}
    for name, (builder, cols, why) in CANDIDATES.items():
        start = time.time()
        model = builder().fit(matrix(train, cols), train["MADE"].to_numpy())
        fitted[name] = (model, cols)
        p = model.predict_proba(matrix(val, cols))[:, 1]
        results.append({"model": name, "inputs": cols, "why": why, "validation": score(val["MADE"], p),
                        "fit_seconds": round(time.time() - start, 1)})
        print(f"{name}: validation log loss {results[-1]['validation']['log_loss']:.4f}", flush=True)
    chosen = min((r for r in results if r["model"] in fitted), key=lambda r: r["validation"]["log_loss"])["model"]
    # Test season: scored once per candidate, after the choice was made.
    for r in results:
        if r["model"] in fitted:
            model, cols = fitted[r["model"]]
            r["test"] = score(test["MADE"], model.predict_proba(matrix(test, cols))[:, 1])
        else:
            r["test"] = score(test["MADE"], np.full(len(test), base_rate))
    model, cols = fitted[chosen]
    sample = test.sample(min(IMPORTANCE_SAMPLE, len(test)), random_state=SEED)
    report = {
        "train_seasons": TRAIN, "validation_season": VALIDATION, "test_season": TEST,
        "selection_rule": "lowest log loss on the validation season; the test season is scored only after the choice",
        "chosen_model": chosen, "candidates": results,
        "permutation_importance": {"model": chosen, "season": TEST, "shots": int(len(sample)),
                                   "repeats": IMPORTANCE_REPEATS,
                                   "features": permutation_importance(model, sample, cols, np.random.default_rng(SEED))},
        "correlation": {"seasons": TRAIN, **correlations(train)},
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    API_OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("chosen_model",)}, indent=2))
    for f in report["permutation_importance"]["features"]:
        print(f"{f['label']:30s} {f['log_loss_rise']:+.5f}  share {f['share']:.1%}")


if __name__ == "__main__":
    main()
