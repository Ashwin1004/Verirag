"""Measure FastAPI app import and `/api/health` cold-start timing (no LLM calls)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> int:
    os.environ.setdefault("LLM_STUB", "1")
    t0 = time.perf_counter()
    from fastapi.testclient import TestClient

    from backend.app.config import Settings
    from backend.app.main import create_app

    t_import = time.perf_counter() - t0
    t1 = time.perf_counter()
    app = create_app(settings=Settings(KNOWLEDGE_BASE="open", LLM_STUB=True))
    client = TestClient(app)
    resp = client.get("/api/health")
    t_health = time.perf_counter() - t1

    print(
        f"import_s={t_import:.3f} health_s={t_health:.3f} "
        f"total_s={t_import + t_health:.3f} status={resp.status_code}"
    )
    return 0 if resp.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
