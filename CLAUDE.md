# Promo Finder — rules for Claude Code

Design source: "Promo Finder — PRD & HLD" (Nov 2026). Build phases 0–6 are listed there.

- Pipeline stages never call the Gemini SDK directly; only `app/llm/client.py` does (via `LLMClient.generate`).
- The LLM never produces timestamps — only event IDs (`E01-041`). `app/pipeline/validator.py` turns IDs into times.
- Every LLM output is validated with a Pydantic schema in `app/llm/schemas.py`.
- Prompts live in `prompts/<task>/<version>.md`; change prompts by adding a new version, not by editing code.
- Tests use `FakeClient`; no test calls the real API.
- Every stage deletes its own partial output before writing, so `run_pipeline` can resume after `run.stage`.
- Never hold a DB write transaction open across an LLM call.
- Schema changes go through Alembic (`alembic revision --autogenerate`), never `create_all` in app code.
- Run `pytest` before every commit.
- Candidates come only from the LLM (highlights → opening & cut). Deterministic keyword signals (`signals.py`) may only nudge a judged clip's score, capped at `SIGNAL_BONUS_MAX`; never add rule-generated candidates back.
