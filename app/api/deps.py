import secrets

from fastapi import Header, HTTPException, Request

from app.config import get_settings


def require_admin(authorization: str | None = Header(default=None),
                  x_admin_token: str | None = Header(default=None)) -> None:
    """Write endpoints need ADMIN_TOKEN as `Authorization: Bearer <token>` or `X-Admin-Token`."""
    expected = get_settings().admin_token
    if not expected:
        raise HTTPException(503, "ADMIN_TOKEN is not configured; write endpoints are disabled")
    given = x_admin_token or (authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None)
    if not given or not secrets.compare_digest(given, expected):
        raise HTTPException(401, "admin token required")


def get_jobs(request: Request):
    return request.app.state.jobs
