"""Weekly refresh of the season in progress, used only to test the models (SCRUM-990).

The season in progress is never offered for recommendations (SCRUM-986). These
helpers replace only that season's data and keep every completed season exactly
as it was, so completed-season results do not move.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

PBP_RELEASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/"


def _season_of(line: str) -> str:
    return line.split(",", 1)[0].strip().strip('"')


def merge_season_lines(main_text: str, pulled_text: str, season: str) -> str:
    """Replace one season's rows in the play-type CSV with a fresh pull.

    Rows of other seasons are kept byte for byte. The pull must have the same
    header and contain only the given season, or nothing is changed.
    """
    main_lines = main_text.splitlines(keepends=True)
    pulled_lines = pulled_text.splitlines(keepends=True)
    if not pulled_lines or pulled_lines[0].strip() != main_lines[0].strip():
        raise ValueError("The new pull's columns differ from the play-type CSV.")
    rows = [line for line in pulled_lines[1:] if line.strip()]
    if not rows:
        raise ValueError(f"The new pull for {season} has no rows; keeping the current data.")
    other = {_season_of(line) for line in rows} - {season}
    if other:
        raise ValueError(f"The new pull contains other seasons: {sorted(other)}")
    newline = "\r\n" if main_lines[0].endswith("\r\n") else "\n"
    rows = [line.rstrip("\r\n") + newline for line in rows]
    kept = [line for line in main_lines[1:] if _season_of(line) != season]
    return "".join([main_lines[0], *kept, *rows])


def season_end_year(season: str) -> int:
    """The year hoopR files a season under, e.g. '2026-27' -> 2027."""
    return int(season[:4]) + 1


def build_pbp_manifest(source_record: Dict, raw_dir: Path, season: str) -> List[Dict]:
    """Download the play-by-play files for a rebuild.

    Completed seasons must still match their recorded hashes. The file for the
    season in progress is downloaded fresh and pinned to its new hash.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    current = f"play_by_play_{season_end_year(season)}.parquet"
    manifest = []
    urls = list(source_record["source_urls"])
    if PBP_RELEASE + current not in urls:
        urls.append(PBP_RELEASE + current)  # first refresh of a new season
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        if url != PBP_RELEASE + name:
            raise ValueError(f"Unexpected source: {url}")
        path = raw_dir / name
        with urllib.request.urlopen(url, timeout=120) as response, path.open("wb") as output:
            while chunk := response.read(1 << 20):
                output.write(chunk)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name != current and digest != source_record["raw_source_hashes"].get(name):
            raise ValueError(f"{name} changed although its season is complete; review it by hand.")
        manifest.append({"name": name, "url": url, "bytes": path.stat().st_size, "sha256": digest,
                         "downloaded_at": datetime.now(timezone.utc).isoformat()})
    (raw_dir / "download-manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
