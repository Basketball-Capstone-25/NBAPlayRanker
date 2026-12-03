# NBA Play Ranker

A decision-support web app for basketball coaches and analysts. Coaches pick a
matchup and get ranked play-type recommendations, adjusted for the game
situation, plus a printable pre-game plan. Analysts explore the play-type and
shot data, check the models, and review shot-level analysis.

- **Live app:** https://nbaplayranker-seven.vercel.app
- **API docs:** https://nba-playranker-api-937082897804.northamerica-northeast1.run.app/docs
- **Specifications:** SRS, SDD and STP in [docs/specifications](docs/specifications)
- **Hosting:** see [DEPLOYMENT.md](DEPLOYMENT.md)
- **Team workflow:** see [CONTRIBUTING.md](CONTRIBUTING.md) for Jira, model, code and test updates

## How it works

1. **Baseline:** each play type's points per possession (PPP) for the matchup,
   shrunk toward the league average when the sample is small.
2. **Stage 1 (ML):** a Ridge model predicts matchup PPP for each play type from
   completed seasons. Coaches can pool one or more completed seasons.
3. **Stage 2 (context):** a trained shot-context model turns the score margin,
   period and time left into a per-play-type adjustment. No hand-set weights.
4. The season in progress is kept out of training and used only to check
   accuracy. A weekly GitHub Actions job refreshes it and opens a pull request.

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 22 LTS and npm

### 1. Clone and install

```bash
git clone https://github.com/Basketball-Capstone-25/NBAPlayRanker.git
cd NBAPlayRanker

# Frontend
npm ci

# Backend
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install --prefer-binary -r requirements.txt
# Development/test tools
pip install --prefer-binary -r requirements-dev.txt
python -m spacy download en_core_web_sm
cd ..
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in:

| Variable | Where to find it |
|----------|-----------------|
| `SUPABASE_JWT_SECRET` | Only needed for legacy HS256 tokens; use the project's legacy JWT secret |
| `SUPABASE_URL` | Supabase project URL; ES256/RS256 tokens are verified through its public JWKS |
| `NEXT_PUBLIC_SUPABASE_URL` | Same as `SUPABASE_URL` |
| `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` | The project's publishable key (`sb_publishable_…`); the SDK also accepts a legacy `anon` key |
| `NEXT_PUBLIC_API_BASE` | `http://localhost:8000` (default for local dev) |

Both applications read this repository-root `.env`. The backend also accepts
`backend/.env` for backend-only overrides; exported shell variables take
precedence over either file. Backend authentication fails closed when credentials are
missing. For ES256/RS256 projects, configure `SUPABASE_URL`; no private signing
key or legacy secret is needed. Never commit either `.env` file.

For isolated local data experiments only, setting `ALLOW_INSECURE_DEV_AUTH=true`
explicitly disables backend authentication and role checks. Its default is
`false`; keep it false for normal login testing and all hosted environments.

### 3. Run

```bash
# Terminal 1 — Backend
cd backend
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m uvicorn application.api_coordination.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
npm run dev
```

Open http://localhost:3000.

The backend health check is http://127.0.0.1:8000/health and its interactive API
documentation is http://127.0.0.1:8000/docs. Login also requires a running
Supabase project with the team's auth/profile schema and matching credentials.
Access is determined by the current protected `profiles.role`. New accounts
remain pending until an administrator assigns their role. Browser CSV/PDF
exports use a same-origin authenticated `/api/exports` route; session tokens
are never placed in download URLs.

To build/run the backend container from the repository root:

```bash
docker build -t nba-playranker-api ./backend
docker run --rm --env-file .env -p 8000:8080 nba-playranker-api
```

---

## Pages

Access depends on the account role (`coach` or `analyst`) stored in Supabase.
New accounts stay pending until an administrator assigns a role.

### Public and signed-in
| Route | Purpose |
|-------|---------|
| `/` | Home page |
| `/login`, `/signup` | Sign in or register |
| `/forgot-password`, `/reset-password` | Password reset by email |
| `/account` | Account details and team (signed in) |
| `/glossary` | Basketball and model terms (signed in) |
| `/data-dictionary` | Column definitions for both datasets (signed in) |

### Coach
| Route | Nav label | Purpose |
|-------|-----------|---------|
| `/matchup-dashboard` | Matchup dashboard | Top plays, opponent weak spots, team profiles and trends for a matchup |
| `/context` | Game context | Re-ranks plays for a game situation (score, period, time left), typed or spoken |
| `/gameplan` | Gameplan | One-page printable pre-game plan with plays, weak spots, defence and notes |

### Analyst
| Route | Nav label | Purpose |
|-------|-----------|---------|
| `/data-explorer` | Data Explorer | Filter, save and export play-type and shot data; data checks |
| `/baseline` | Baseline | Transparent baseline rankings with court diagrams |
| `/model-metrics` | Model Metrics | PPP model errors, holdout results and the Stage 2 shot model |
| `/statistical-analysis` | Feature Analysis | Play-type model features and distributions |
| `/shot-plan` | Shot Analysis | Shot-type and zone rankings, heatmap and clutch tables |
| `/request-log` | Request Log | Recent API requests with endpoint, time and status |

Older routes (`/matchup`, `/shot-explorer`, `/shot-heatmap`,
`/shot-model-metrics`, `/shot-statistical-analysis`) redirect to the pages above.

---

### Datasets

Two datasets are included in the repository:

1. **Synergy play-type data** (`backend/data/synergy_playtypes_2019_2025_players.csv`) — historical play-type performance by team, opponent, and season. Powers the baseline and context-ML recommendation engines. Precomputed predictions are in `backend/data/ml_offense_ppp_predictions.csv`.

2. **NBA play-by-play shots** (`backend/data/pbp/`) — shot records sourced via hoopR. The distributed `shots_clean.parquet`, `shots_agg.parquet`, `shots_agg_league.parquet` and `cache/shots_canonical.parquet` power the shot explorer, heatmaps, shot plans, and shot model analysis. The raw download is not needed to serve these generated files.

To rebuild missing/stale aggregates and the canonical cache from the clean data,
run from the repository root with the backend environment activated:

```bash
python backend/data/etl/build_pbp_pipeline.py
```

To rebuild the clean data too, obtain the original
`backend/data/pbp/nba_pbp_2021_present.parquet` using the team's source snapshot or
`backend/data/etl/download_hoopr_pbp.R`, then run the same command with `--force`.
This intentionally requires the raw source and regenerates derived files.

---

## Tests

From the repository root after installing the development requirements:

```bash
backend/.venv/bin/python -m pytest backend/tests -v
npx vitest run --maxWorkers=1
npx tsc --noEmit
npm run build
```

On Windows, use `backend\.venv\Scripts\python` for the Python command. For the
faster backend subset, add `-m "not integration"`. Backend tests are in
`backend/tests` and frontend tests are in `tests`. CI runs both suites on every
push. Passing tests do not replace the coach and analyst browser walkthrough on
the deployed app; the manual test plan is in Jira (BST).

---

## Tech Stack

- **Frontend:** Next.js 15, React 19, TypeScript, Supabase SSR
- **Backend:** FastAPI, Python 3.11, pandas, PyArrow
- **ML:** scikit-learn (Ridge for play-type PPP; a selected classifier for the Stage 2 shot-context model), SciPy
- **Language input:** spaCy and NLTK for typed or spoken game situations
- **Auth:** Supabase
- **Visualization and export:** SportyPy (court diagrams), Matplotlib (heatmaps), ReportLab (PDF)
- **Hosting:** Vercel (frontend), Google Cloud Run (API), GitHub Actions (CI, deploy, weekly refresh)
- **Testing:** pytest, Vitest
