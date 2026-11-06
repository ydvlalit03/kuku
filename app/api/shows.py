from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.db.models import Episode, Event, Show
from app.db.session import get_db
from app.ingest import ingest_show, read_upload

router = APIRouter(tags=["shows"])


def show_out(db: Session, show: Show) -> dict:
    eps = db.scalars(select(Episode).where(Episode.show_id == show.id).order_by(Episode.number)).all()
    n_events = db.scalar(select(func.count(Event.id)).join(Episode).where(Episode.show_id == show.id))
    return {
        "show_id": show.id, "name": show.name, "episode_count": len(eps), "event_count": n_events,
        "total_duration_s": round(sum(e.duration_s for e in eps), 1),
        "episodes": [{"number": e.number, "duration_s": e.duration_s, "logline": e.logline} for e in eps],
        "parse_warnings": show.parse_warnings, "created_at": show.created_at,
    }


@router.post("/shows", dependencies=[Depends(require_admin)], status_code=201)
async def create_show(files: list[UploadFile] = File(...), name: str | None = Form(None),
                      db: Session = Depends(get_db)):
    texts: dict[str, str] = {}
    try:
        for f in files:
            texts.update(read_upload(f.filename or "upload.txt", await f.read()))
        show = ingest_show(db, name or (files[0].filename or "show").rsplit(".", 1)[0], texts)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return show_out(db, show)


@router.get("/shows/{show_id}")
def get_show(show_id: int, db: Session = Depends(get_db)):
    show = db.get(Show, show_id)
    if not show:
        raise HTTPException(404, "show not found")
    return show_out(db, show)
