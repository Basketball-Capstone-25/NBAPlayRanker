"""Weekly refresh of the season in progress, for testing the models only (SCRUM-990).

Run from backend/. The GitHub workflow .github/workflows/weekly-season-refresh.yml
calls these steps in order and opens a pull request with the result:

  python data/etl/refresh_season_in_progress.py season
      Print the season in progress, or nothing between seasons.
  python data/etl/refresh_season_in_progress.py shots --work DIR
      Download the play-by-play files (completed seasons must match their
      recorded hashes), rebuild the shot files and replace the runtime copies.
  python data/etl/refresh_season_in_progress.py synergy --pulled FILE
      Replace the season-in-progress rows of the play-type CSV with a fresh pull.
  python data/etl/refresh_season_in_progress.py evaluate
      Rebuild the saved predictions and re-score both models, including the
      season in progress.

Recommendations never use the season in progress (SCRUM-986), so this only
changes what the accuracy checks see.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from domain.baseline_recommendation.season_scope import in_progress_season  # noqa: E402
from infrastructure.data_access.season_refresh import build_pbp_manifest, merge_season_lines  # noqa: E402

PBP_DIR = BACKEND / "data" / "pbp"
SYNERGY_CSV = BACKEND / "data" / "synergy_playtypes_2019_2025_players.csv"
EVIDENCE = BACKEND.parent / "docs" / "model" / "season-refresh"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _require_season() -> str:
    season = in_progress_season()
    if not season:
        raise SystemExit("No season is in progress; nothing to refresh.")
    return season


def refresh_shots(work: Path) -> None:
    """Rebuild the shot files from fresh play-by-play and replace the runtime copies."""
    from rebuild_shots_from_hoopr import rebuild

    season = _require_season()
    record = json.loads((PBP_DIR / "shots_clean.parquet.source.json").read_text())
    raw, staging = work / "raw", work / "staging"
    build_pbp_manifest(record, raw, season)
    rebuild(raw, staging)
    copied = []
    for path in sorted(staging.rglob("*")):
        relative = path.relative_to(staging)
        target = PBP_DIR / relative
        if path.is_file() and (path.suffix == ".parquet" or path.name.endswith(".parquet.source.json")) and target.exists():
            shutil.copyfile(path, target)
            copied.append(str(relative))
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    validation = json.loads((staging / "validation.json").read_text())
    summary = {"season": season, "refreshed_at": _now(), "copied": copied,
               "seasons": validation["seasons"], "quality": validation["quality"],
               "quality_exclusions": validation["quality_exclusions"]}
    (EVIDENCE / "shots.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Refreshed {season} shots; replaced {len(copied)} files.")


def refresh_synergy(pulled: Path) -> None:
    """Merge a fresh Synergy pull for the season in progress into the play-type CSV."""
    season = _require_season()
    with SYNERGY_CSV.open(newline="", encoding="utf-8") as handle:
        main_text = handle.read()
    with pulled.open(newline="", encoding="utf-8") as handle:
        merged = merge_season_lines(main_text, handle.read(), season)
    with SYNERGY_CSV.open("w", newline="", encoding="utf-8") as handle:
        handle.write(merged)
    record_path = SYNERGY_CSV.with_name(SYNERGY_CSV.name + ".source.json")
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    record["version"] = "sha256:" + hashlib.sha256(SYNERGY_CSV.read_bytes()).hexdigest()
    record["pulled_at"] = _now()
    record.setdefault("season_downloaded_at", {})[season] = record["pulled_at"]
    record["notes"] = (f"Weekly refresh replaced the {season} rows only (SCRUM-990). "
                       "Other seasons keep their earlier download dates.")
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    rows = sum(1 for line in merged.splitlines()[1:] if line.split(",", 1)[0].strip('"') == season)
    print(f"Refreshed {season} play types: {rows} rows.")


def evaluate() -> None:
    """Rebuild the saved predictions and re-score both models, including the season in progress."""
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    subprocess.run([python, str(BACKEND / "data/etl/rebuild_playtype_artifacts.py"),
                    "--evidence-dir", str(EVIDENCE)], check=True, cwd=BACKEND)
    subprocess.run([python, str(BACKEND / "data/etl/build_context_shot_model.py"), "--metrics-only"],
                   check=True, cwd=BACKEND)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("season")
    shots = steps.add_parser("shots")
    shots.add_argument("--work", type=Path, required=True)
    synergy = steps.add_parser("synergy")
    synergy.add_argument("--pulled", type=Path, required=True)
    steps.add_parser("evaluate")
    args = parser.parse_args()
    if args.step == "season":
        print(in_progress_season() or "")
    elif args.step == "shots":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        refresh_shots(args.work)
    elif args.step == "synergy":
        refresh_synergy(args.pulled)
    else:
        evaluate()


if __name__ == "__main__":
    main()
