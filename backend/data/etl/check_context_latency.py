"""Measure Context ML response time against its target and save the result (SCRUM-989).

Target: warm requests within 1 s at the 95th percentile, and the first request
after the API has started within 5 s. Times are measured in-process with the
FastAPI test client, so they exclude the network and Cloud Run container start.

Run from backend/:  python data/etl/check_context_latency.py
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
os.chdir(BACKEND)
os.environ.setdefault("ALLOW_INSECURE_DEV_AUTH", "true")

OUT = BACKEND.parent / "docs" / "model" / "context-latency.json"
WARM_P95_TARGET = 1.0
FIRST_TARGET = 5.0
WARM_ROUNDS = 10


def main() -> None:
    import logging

    logging.disable(logging.INFO)
    start = time.perf_counter()
    from fastapi.testclient import TestClient
    from application.api_coordination import app as app_module

    startup = time.perf_counter() - start
    client = TestClient(app_module.app)
    seasons = app_module.RECOMMENDATION_SEASONS
    one, several = seasons[-1], ",".join(seasons[-3:])
    cases = [
        {"season": one, "our": "LAC", "opp": "BOS", "margin": -3, "period": 4, "time_remaining": 30},
        {"season": one, "our": "TOR", "opp": "DEN", "margin": 0, "period": 2, "time_remaining": 360},
        {"season": several, "our": "MIA", "opp": "NYK", "margin": 5, "period": 4, "time_remaining": 120},
        {"season": one, "our": "GSW", "opp": "LAL", "margin": -1, "period": 5, "time_remaining": 20},
    ]

    def timed(params):
        t = time.perf_counter()
        response = client.get("/rank-plays/context-ml", params={**params, "k": 5})
        if response.status_code != 200:
            raise SystemExit(f"Context ML returned {response.status_code}: {response.text[:200]}")
        return time.perf_counter() - t

    first = timed(cases[0])
    warm = sorted(timed(case) for _ in range(WARM_ROUNDS) for case in cases)
    p95 = warm[int(0.95 * len(warm)) - 1]
    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "scope": "in-process FastAPI test client; excludes network and Cloud Run container start",
        "targets": {"warm_p95_seconds": WARM_P95_TARGET, "first_request_seconds": FIRST_TARGET},
        "startup_seconds": round(startup, 2),
        "first_request_seconds": round(first, 3),
        "warm": {"requests": len(warm), "median_seconds": round(statistics.median(warm), 3),
                 "p95_seconds": round(p95, 3), "max_seconds": round(warm[-1], 3)},
        "meets_target": bool(p95 <= WARM_P95_TARGET and first <= FIRST_TARGET),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
