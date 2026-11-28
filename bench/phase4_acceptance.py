"""Exercise the final API with the real models and all three formats."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from meetai import web

from .data import ROOT, WORK
from .phase4 import write


def main():
    WORK.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=WORK) as folder:
        web.CACHE = Path(folder) / "api.sqlite"
        client = TestClient(web.app)
        assert client.get("/health").json() == {"status": "ready"}

        def call(path, operation="ask", **fields):
            response = client.post(
                "/analyze",
                data={"operation": operation, **fields},
                files={"transcript": (path.name, path.read_bytes())},
            )
            response.raise_for_status()
            return response.json()

        cases = {}
        for extension in ("txt", "md", "pdf"):
            query = {"question": "Who is the current launch owner?", "trace": "true"}
            response = call(ROOT / f"examples/launch.{extension}", **query)
            assert any(
                "Priya" in c["text"] and "3" in c["cites"] for c in response["claims"]
            )
            assert call(ROOT / f"examples/launch.{extension}", **query)["cache_hit"]
            cases[extension] = response["claims"]
        assert cases["txt"] == cases["md"] == cases["pdf"]
        path = ROOT / "examples/riverside.txt"
        summary = call(path, "summary")
        minutes = call(path, "extract")
        assert len(summary["claims"]) >= 2
        assert {"action", "decision", "open_issue"} <= {
            r["kind"] for r in minutes["items"]
        }
        assert any(
            (r.get("owner") or {}).get("value") == "Pablo"
            and (r.get("deadline") or {}).get("value") == "May 14"
            for r in minutes["items"]
        )
        result = {
            "input_parity": cases,
            "summary": summary["claims"],
            "minutes": minutes["items"],
            "repeated_requests_cache_hit": 3,
            "frontend_loaded": False,
        }
        if not os.getenv("MEETAI_SKIP_STREAMLIT_TEST"):
            view = AppTest.from_file(str(ROOT / "app.py")).run()
            assert (
                not view.exception
                and view.title[0].value == "MeetAI"
                and view.button[0].disabled
            )
            result["frontend_loaded"] = True
        write(WORK / "phase4-interface.json", result)
        print(
            json.dumps(
                {
                    k: len(v) if isinstance(v, (list, dict)) else v
                    for k, v in result.items()
                }
            )
        )


if __name__ == "__main__":
    main()
