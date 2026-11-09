"""Model & API-key settings for the Settings page. Every route needs the admin token.
Keys go in, masks come out: no route ever returns a stored key."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.models import LLMProvider
from app.db.session import SessionLocal, get_db
from app.llm.client import LLMError, _strip_fences
from app.llm.registry import KIND_LABELS, KINDS, build_client, defaults, effective_config, from_env, from_row
from app.llm.schemas import RankReasonOut
from app.config import get_settings
from app.secrets import SecretsUnavailable, decrypt, encrypt, mask

router = APIRouter(prefix="/settings/llm", tags=["settings"], dependencies=[Depends(require_admin)])
JSON_MODES = ("schema", "object", "prompt")
TEST_PROMPT = ('Connection test. Reply with exactly this JSON and nothing else: '
               '{"reasons": [{"rank": 1, "reason": "connection ok"}]}')


def _row(db: Session, kind: str, create: bool = False) -> LLMProvider | None:
    if kind not in KINDS:
        raise HTTPException(404, f"unknown provider {kind}; use one of {', '.join(KINDS)}")
    row = db.scalar(select(LLMProvider).where(LLMProvider.kind == kind))
    if row is None and create:
        d = defaults(kind)
        row = LLMProvider(kind=kind, label="", base_url=d["base_url"], models=d["models"], json_mode="schema",
                          keys=[], active=False)
        db.add(row)
        db.flush()
    return row


def _view(db: Session) -> dict:
    s = get_settings()
    eff = effective_config(db)
    env = from_env(s) if s.llm_provider != "fake" else None
    rows = {r.kind: r for r in db.scalars(select(LLMProvider))}
    providers = {}
    for kind in KINDS:
        r, d = rows.get(kind), defaults(kind)
        providers[kind] = {
            "kind": kind, "name": KIND_LABELS[kind], "saved": r is not None,
            "label": r.label if r else "", "base_url": (r.base_url if r else "") or d["base_url"],
            "models": (r.models if r else None) or d["models"], "json_mode": r.json_mode if r else "schema",
            "keys": [{"id": k["id"], "mask": k["mask"], "added_at": k.get("added_at"),
                      "readable": decrypt(k["enc"]) is not None} for k in (r.keys if r else [])],
            "active": bool(r and r.active), "defaults": d,
        }
    return {"effective": eff.public() if eff else None,
            "env": env.public() if env else None,
            "providers": providers}


@router.get("")
def get_llm_settings(db: Session = Depends(get_db)):
    return _view(db)


@router.put("/{kind}")
def save_provider(kind: str, body: dict = Body(...), db: Session = Depends(get_db)):
    """Body (all optional): label, base_url, models (list or comma/newline string), json_mode,
    add_keys (list of plain keys), remove_key_ids (list), activate (bool)."""
    row = _row(db, kind, create=True)
    if "label" in body:
        row.label = str(body["label"] or "")[:64]
    if "base_url" in body:
        url = str(body["base_url"] or "").strip().rstrip("/")
        if url and not url.startswith(("http://", "https://")):
            raise HTTPException(422, "base_url must start with http:// or https://")
        row.base_url = url
    if "models" in body:
        raw = body["models"]
        items = raw if isinstance(raw, list) else str(raw or "").replace("\n", ",").split(",")
        row.models = list(dict.fromkeys(m.strip() for m in items if str(m).strip()))
    if "json_mode" in body:
        if body["json_mode"] not in JSON_MODES:
            raise HTTPException(422, f"json_mode must be one of {JSON_MODES}")
        row.json_mode = body["json_mode"]
    keys = list(row.keys or [])
    if body.get("remove_key_ids"):
        drop = set(body["remove_key_ids"])
        keys = [k for k in keys if k["id"] not in drop]
    for plain in body.get("add_keys") or []:
        plain = str(plain).strip()
        if not plain:
            continue
        if kind != "gemini" and keys:
            keys = []  # OpenAI-compatible providers use one key: a new key replaces the old one
        try:
            keys.append({"id": uuid.uuid4().hex[:8], "enc": encrypt(plain), "mask": mask(plain),
                         "added_at": datetime.now(timezone.utc).isoformat()})
        except SecretsUnavailable as e:
            raise HTTPException(422, str(e)) from e
    row.keys = keys
    if body.get("activate"):
        db.execute(update(LLMProvider).values(active=False))
        row.active = True
    db.commit()
    return _view(db)


@router.post("/{kind}/activate")
def activate(kind: str, db: Session = Depends(get_db)):
    row = _row(db, kind, create=True)
    cfg = from_row(row)
    if not cfg.ready():
        raise HTTPException(422, f"{KIND_LABELS[kind]} is not ready: add a key, models"
                                 + (" and a base URL" if kind == "openai" else ""))
    db.execute(update(LLMProvider).values(active=False))
    row.active = True
    db.commit()
    return _view(db)


@router.post("/use-env")
def use_env(db: Session = Depends(get_db)):
    """Deactivate saved providers; runs fall back to the environment variables."""
    db.execute(update(LLMProvider).values(active=False))
    db.commit()
    return _view(db)


@router.post("/{kind}/test")
def test_provider(kind: str, db: Session = Depends(get_db)):
    """One tiny real call with the saved settings of `kind` (or the env settings if none are saved)."""
    row = _row(db, kind)
    cfg = from_row(row) if row else None
    if cfg is None or not cfg.ready():
        env = from_env(get_settings())
        cfg = env if env and env.kind == kind and env.ready() else cfg
    if cfg is None or not cfg.ready():
        raise HTTPException(422, f"{KIND_LABELS[kind]} is not configured yet")
    client = build_client(cfg, SessionLocal)
    t0 = time.monotonic()
    try:
        text = client._call_with_backoff("connection_test", "v0", TEST_PROMPT, RankReasonOut, 0.0, {}, None)
        out = RankReasonOut.model_validate_json(_strip_fences(text))
        return {"ok": True, "provider": kind, "source": cfg.source, "models": cfg.models,
                "latency_ms": int((time.monotonic() - t0) * 1000), "reply": out.reasons[0].reason if out.reasons else ""}
    except (LLMError, ValueError) as e:
        return {"ok": False, "provider": kind, "source": cfg.source, "models": cfg.models,
                "latency_ms": int((time.monotonic() - t0) * 1000), "error": str(e)[:400]}
