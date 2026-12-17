"""How the dashboard talks to the Ihuza API.

- If IHUZA_API_URL is set (e.g. http://127.0.0.1:8000), calls the running FastAPI service
  over HTTP, like any other client.
- Otherwise runs the same FastAPI app in-process (FastAPI TestClient): same endpoints,
  same validation and logging, but one process. That keeps a one-click online deployment
  (e.g. Streamlit Community Cloud) possible without a second server.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class ApiError(Exception):
    def __init__(self, status: int, detail):
        self.status, self.detail = status, detail
        super().__init__(f"{status}: {detail}")


class IhuzaClient:
    def __init__(self, base_url: str | None = None, timeout: float = 30):
        self.base_url = (base_url or os.environ.get("IHUZA_API_URL") or "").rstrip("/")
        if self.base_url:
            import requests
            self._s = requests.Session()
            self.mode = f"remote API ({self.base_url})"
        else:
            from fastapi.testclient import TestClient

            from ihuza.api.main import app
            self._tc = TestClient(app)
            self._tc.__enter__()          # runs the lifespan: loads model + database
            self.mode = "built-in API (same process)"
        self.timeout = timeout

    def _call(self, method: str, path: str, **kw):
        if self.base_url:
            r = self._s.request(method, self.base_url + path, timeout=self.timeout, **kw)
        else:
            r = self._tc.request(method, path, **kw)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(r.status_code, detail)
        return r.json()

    def get(self, path: str, headers: dict | None = None, **params):
        return self._call("GET", path, params=params, headers=headers or {})

    def post(self, path: str, body: dict):
        return self._call("POST", path, json=body)
