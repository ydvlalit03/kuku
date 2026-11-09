"""Encrypts API keys saved from the Settings page.

The Fernet key comes from SECRET_KEY, or from ADMIN_TOKEN when SECRET_KEY is unset. Changing that value
makes saved keys unreadable (they show as "cannot decrypt" and must be re-entered). Plain keys are never
returned by the API; the UI only sees masks like "AIza…x9Qk".
"""
from __future__ import annotations

import base64
import hashlib
import os

from cryptography.fernet import Fernet, InvalidToken

from app.config import get_settings


class SecretsUnavailable(RuntimeError):
    pass


def _fernet() -> Fernet:
    seed = os.environ.get("SECRET_KEY") or get_settings().admin_token
    if not seed:
        raise SecretsUnavailable("set SECRET_KEY (or ADMIN_TOKEN) before saving API keys")
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(seed.encode()).digest()))


def encrypt(plain: str) -> str:
    return _fernet().encrypt(plain.encode()).decode()


def decrypt(token: str) -> str | None:
    try:
        return _fernet().decrypt(token.encode()).decode()
    except (InvalidToken, SecretsUnavailable, ValueError):
        return None


def mask(key: str) -> str:
    k = key.strip()
    return f"{k[:4]}…{k[-4:]}" if len(k) > 10 else "…" + k[-2:]
