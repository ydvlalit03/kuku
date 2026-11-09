# Promo Finder

FastAPI service that reads a microdrama's screenplays and returns a ranked list of 20–60 s promo
clips, each with exact timestamps, hook, cliffhanger and a one-line reason.

Pipeline (v2, LLM only):
parse → show bible (LLM, picks a highlight rulebook) → highlights (LLM, 1 call/episode) → opening & cut
(code lists allowed event IDs, LLM picks, 1 call/episode) → validator → judge v2 (LLM: per-parameter
evidence, reasoning, score, confidence; code caps a score whose evidence is in the wrong place) → ranker.

The LLM only points at event IDs; code owns every timestamp and hard rule. Deterministic script signals
(`app/pipeline/signals.py`: a slap in the opening, an open last line, a sound cue at the cut) add at most
`SIGNAL_BONUS_MAX` (0.5 of 10) to a judged clip; they never create candidates. Rulebooks live in
`prompts/rulebooks/` (female_lead, male_lead, general). A run needs an LLM: Gemini keys, or
`LLM_PROVIDER=fake` for an offline demo and tests.

## Local

```bash
uv venv -p 3.12 .venv && uv pip install -r requirements.txt --python .venv/bin/python
.venv/bin/pytest -q
export ADMIN_TOKEN=dev SEED_ON_START=true GEMINI_API_KEYS=...   # or LLM_PROVIDER=fake (offline)
.venv/bin/alembic upgrade head && .venv/bin/uvicorn app.main:app --reload
```

With `SEED_ON_START=true` and an empty DB, the 50 sample episodes in `data/sample_show/` load as show 1.

```bash
curl -X POST localhost:8000/shows/1/runs -H "Authorization: Bearer dev" -H 'content-type: application/json' \
     -d '{"episodes": [1, 2, 3]}'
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
| POST | `/shows/{id}/runs` | admin | Start a run (422 if no LLM is configured). Body: `use_bible`, `weights`, `signal_bonus_max`, `top_n`, `max_per_episode`, `episodes`, `prompt_versions` |
| GET | `/runs/{id}` | – | Status, last finished stage, per-stage progress |
| POST | `/runs/{id}/resume` | admin | Continue a failed/interrupted run after its last finished stage |
| GET | `/runs/{id}/promos` | – | Ranked promos; `?format=csv` |
| GET | `/runs/{id}/candidates` | – | Every candidate with judge output and reject reasons |
| GET | `/promos/{id}` | – | One promo with its transcript |
| GET | `/runs/{id}/export` | – | Finished run as seed JSON; save as `data/seed/seed_run.json` and a fresh deploy imports it on first boot |

Admin token: `Authorization: Bearer <ADMIN_TOKEN>` or `X-Admin-Token`.

## Environment

`DATABASE_URL`, `ADMIN_TOKEN`, `LLM_PROVIDER` (gemini | fake), `SIGNAL_BONUS_MAX` (0.5), `SEED_ON_START`, and Gemini:

| Variable | Meaning |
|---|---|
| `GEMINI_API_KEYS` | Comma-separated keys. The router (`app/llm/router.py`) rotates across them round-robin |
| `GEMINI_API_KEY` | Single key; merged into the list above |
| `GEMINI_MODELS` | Fallback order (default `gemini-3.5-flash,gemini-3-flash-preview,gemini-3.5-flash-lite,gemini-3.1-flash-lite`); 3.7/3.8-flash were returning 503 "high demand" in Nov 2026 |
| `GEMINI_MODEL` | Used when `GEMINI_MODELS` is empty (default `gemini-3.5-flash`) |
| `GEMINI_RPM` | Requests per minute **per key** (default 8) |
| `GEMINI_TIMEOUT_S` | Per-request timeout (default 90) |

Router rules: 429 → that key cools down for the server's `retryDelay` (1 h for a daily quota) and the next
key is tried; invalid key (400/401/403) → key disabled; 404 for a model → that model skipped for that key;
5xx/timeout → model cools 30 s and the next model is tried. `llm_calls` records `model` and `key_slot`
(1-based index, never the key). `/health` shows per-key status with masked keys.

## Web UI

Light theme, one job per page (`app/api/views.py` lists them):
`/` shows + latest top promos · `/shows/{id}/view` episodes and runs · `/r/{id}` run overview (pipeline, model used,
LLM usage, top 5) · `/r/{id}/promos` all promos + map + filters · `/r/{id}/p/{rank}` one promo for review
(transcript with hook/cut windows and the judge's evidence lines, every reason, ← → to move) ·
`/r/{id}/candidates` everything proposed and why it was dropped · `/new` upload / add episodes ·
`/settings` models & keys · `/about` how it works. Viewing, uploading and running need no token; only models & keys (`/settings`) need the admin token.

**Models & keys** (`/settings`, API under `/settings/llm`): pick Gemini, Hugging Face or a custom
OpenAI-compatible endpoint (e.g. Kuku's own model), edit the model fallback list, add/remove keys and press
**Test connection**. Keys are Fernet-encrypted in `llm_providers` (key from `SECRET_KEY`, else `ADMIN_TOKEN` —
changing it makes saved keys unreadable) and the API only ever returns masks. The active provider applies to new
runs; each run records the provider/models it used. With nothing saved, the env variables below are used.

## Swapping the model (OpenAI-compatible)

`app/llm/openai_compat.py` talks to any `POST {base_url}/chat/completions` endpoint. It asks for
`response_format: json_schema`, falls back per model to `json_object` and then to the schema in the prompt,
strips `<think>` blocks, falls back across `OPENAI_MODELS` on 404/429/5xx/timeouts, and turns HTTP 402 (no
credits) into a resumable stop. Prompts, cache, validation and logging are shared with Gemini.

| Setup | Variables |
|---|---|
| Hugging Face Inference Providers | `LLM_PROVIDER=huggingface`, `HF_TOKEN=hf_...` (needs Inference Providers credits; optional `OPENAI_MODELS`) |
| Any OpenAI-compatible API (OpenAI, vLLM, Together, OpenRouter, Kuku's own) | `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODELS` |
| Tuning | `OPENAI_RPM` (30), `OPENAI_TIMEOUT_S` (120), `OPENAI_JSON_MODE` (schema / object / prompt) |

HF default models, picked 9 Nov 2026 from the router catalog (`GET https://router.huggingface.co/v1/models`:
live, JSON-schema support, long context) and BenchLM's open-weight board:

| Model | BenchLM open-weight rank | Cheapest live price (in/out per M tokens) | Est. cost per 50-episode show |
|---|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash` (default) | #4 | $0.20 / $0.60 | ≈ $0.20 |
| `zai-org/GLM-5.3` (fallback) | #10 | $0.90 / $4.00 | ≈ $1.10 |
| `Qwen/Qwen3.8-27B` (fallback; Cerebras ~850 tok/s) | #22 | $0.99 / $1.49 (Cerebras) | ≈ $0.80 |
| `moonshotai/Kimi-K3` (quality option) | #2 | $2.85 / $14.25 | ≈ $3.90 |

A show is ~152 calls, ~0.6M input and ~0.15M output tokens (estimate). Verified end to end through this
client against Gemini's OpenAI endpoint (2 episodes, 8/8 calls OK, all schemas valid); not yet run against
HF itself (needs an HF token with credits).

## Railway

One project, two services: this repo (Dockerfile, `railway.toml` sets the `/health` check) and Postgres.
Set `DATABASE_URL=${{Postgres.DATABASE_URL}}` plus the variables above on the app service, then generate
a public domain.

## Raw outputs

v1 pipeline (proposer + rule windows) runs, kept for comparison. `outputs/run_1_rule_only/` and `outputs/run_2_gemini_full/` hold the unedited API output of both runs on all 50 episodes
(`run.json`, `promos.json`, `promos.csv`, `candidates.json`). Run 2: 239 candidates (153 LLM, 86 rule), 128 valid,
109 dropped as near-duplicates, 2 too short; top 30 = 28 LLM + 2 rule, from 27 different episodes; all 30 are 20–60 s
and cut on line boundaries.

## Status

- [x] Phase 0 — skeleton, config, `/health`, Dockerfile, Railway config (deploy pending)
- [x] Phase 1 — parser (50/50 episodes, 3,727 events), models, Alembic, `POST/GET /shows`
- [x] Phase 2 — rule candidates, validator, ranker, orchestrator, background jobs, FakeClient, promos/candidates/CSV
- [x] Phase 3 — GeminiClient with multi-key router + model fallback, cache, retries, v1 prompts; real run on 3 episodes OK, re-run = 0 calls
- [x] Phase 4 — HTML results page + admin panel; first boot imports `data/seed/seed_run.json` (full Gemini run), falls back to a rule-only run
- [x] v2 step 1 — highlights → opening & cut → judge v2 (evidence/reasoning/confidence) + small signal bonus; rule candidates removed
- [ ] v2 step 2 — rank v2 (gates, diversity, listwise re-rank, launch packs)
- [ ] v2 step 3 — stitched promos (cold open, multi-episode)
- [ ] Phase 5 — editor review, labels, gold set, `/runs/{id}/eval`
- [ ] Phase 6 — prompt iteration
