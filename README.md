# Promo Finder

FastAPI service that reads a microdrama's screenplays and returns a ranked list of 20–60 s promo
clips, each with exact timestamps, hook, cliffhanger and a one-line reason.

Pipeline: parse → show bible (LLM) → proposer (LLM) + rule windows → validator → judge (LLM) → ranker.
The LLM only points at event IDs; code owns every timestamp and hard rule. Without a Gemini key the
service runs rule-only.

## Local

```bash
uv venv -p 3.12 .venv && uv pip install -r requirements.txt --python .venv/bin/python
.venv/bin/pytest -q
export ADMIN_TOKEN=dev SEED_ON_START=true      # GEMINI_API_KEY=... to enable the LLM
.venv/bin/alembic upgrade head && .venv/bin/uvicorn app.main:app --reload
```

With `SEED_ON_START=true` and an empty DB, the 50 sample episodes in `data/sample_show/` load as show 1.

```bash
curl -X POST localhost:8000/shows/1/runs -H "Authorization: Bearer dev" -H 'content-type: application/json' \
     -d '{"use_llm": false}'
curl localhost:8000/runs/1
curl localhost:8000/runs/1/promos
curl 'localhost:8000/runs/1/promos?format=csv'
```

Upload another show: `curl -X POST localhost:8000/shows -H "Authorization: Bearer dev" -F files=@show.zip`.

## API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | – | Liveness + DB check |
| POST | `/shows` | admin | Upload a zip or .txt files; parse and store |
| GET | `/shows/{id}` | – | Show info, episode count, parse warnings |
| POST | `/shows/{id}/runs` | admin | Start a run. Body: `use_llm`, `use_bible`, `weights`, `top_n`, `max_per_episode`, `episodes`, `prompt_versions` |
| GET | `/runs/{id}` | – | Status, last finished stage, per-stage progress |
| POST | `/runs/{id}/resume` | admin | Continue a failed/interrupted run after its last finished stage |
| GET | `/runs/{id}/promos` | – | Ranked promos; `?format=csv` |
| GET | `/runs/{id}/candidates` | – | Every candidate with judge output and reject reasons |
| GET | `/promos/{id}` | – | One promo with its transcript |

Admin token: `Authorization: Bearer <ADMIN_TOKEN>` or `X-Admin-Token`.

## Environment

`DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-2.5-flash`), `GEMINI_RPM` (8),
`ADMIN_TOKEN`, `USE_LLM`, `DEFAULT_PROMPT_VERSION` (v1), `SEED_ON_START`.

## Railway

One project, two services: this repo (Dockerfile, `railway.toml` sets the `/health` check) and Postgres.
Set `DATABASE_URL=${{Postgres.DATABASE_URL}}` plus the variables above on the app service, then generate
a public domain.

## Status

- [x] Phase 0 — skeleton, config, `/health`, Dockerfile, Railway config (deploy pending)
- [x] Phase 1 — parser (50/50 episodes, 3,727 events), models, Alembic, `POST/GET /shows`
- [x] Phase 2 — rule candidates, validator, ranker, orchestrator, background jobs, FakeClient, promos/candidates/CSV
- [~] Phase 3 — GeminiClient, cache, limiter, retries, v1 prompts written; not yet run against the real API
- [~] Phase 4 — HTML results page + admin panel, rule-only seed run on first boot (seed_run.json with LLM results pending)
- [ ] Phase 5 — labels, gold set, `/runs/{id}/eval`
- [ ] Phase 6 — prompt iteration
