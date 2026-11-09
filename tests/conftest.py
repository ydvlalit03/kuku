import os
import tempfile
from pathlib import Path

# Configure the app before any app module is imported.
_tmp = tempfile.mkdtemp(prefix="promo_finder_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["ADMIN_TOKEN"] = "test-token"
os.environ.pop("GEMINI_API_KEY", None)
os.environ["SEED_ON_START"] = "false"
os.environ["LLM_PROVIDER"] = "fake"  # candidates come only from the LLM; tests use FakeClient

import pytest  # noqa: E402
from sqlalchemy import delete  # noqa: E402

from app.db.models import Base, LLMCache, LLMCall  # noqa: E402
from app.db.session import SessionLocal, engine  # noqa: E402
from app.ingest import ingest_show, load_dir  # noqa: E402

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_show"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
AUTH = {"Authorization": "Bearer test-token"}

Base.metadata.create_all(engine)


@pytest.fixture(autouse=True)
def _clean_llm_tables():
    with SessionLocal() as db:
        db.execute(delete(LLMCache))
        db.execute(delete(LLMCall))
        db.commit()
    yield


@pytest.fixture
def db():
    with SessionLocal() as s:
        yield s


@pytest.fixture(scope="session")
def sample_files():
    files = load_dir(SAMPLE_DIR)
    if not files:
        pytest.skip("sample show not present in data/sample_show")
    return files


@pytest.fixture
def sample_show(db, sample_files):
    return ingest_show(db, "sample", sample_files)
