"""Unit tests for the dashboard run history built in main.py.

main.py wires the whole app at import time, so it is imported here with an in-memory
database, no scheduler and no log file. No Ollama or Qdrant needed.

Run from the project root:
    python -m pytest tests/unit/test_main.py -v
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import config


@pytest.fixture(scope="module")
def main_module():
    sys.modules.pop("main", None)
    with patch.object(config, "DATABASE_URI", "sqlite:///:memory:"), \
            patch.object(config, "LIFECYCLE_ENABLED", False), \
            patch("utils.logger.setup_logging"):
        module = importlib.import_module("main")
    yield module
    sys.modules.pop("main", None)


@pytest.mark.parametrize(("memory_need", "status"), [
    ("SEMANTIC", "success"),
    ("MULTI", "success"),
    ("PROFILE", "success"),      # searches memories too
    ("NONE", "skipped"),
    ("RECENT", "skipped"),
    ("WEB_SEARCH", "skipped"),
])
def test_dashboard_shows_whether_memory_search_ran(main_module, memory_need, status):
    ctx = {"classification": {"memory_need": memory_need, "confidence": 0.9}}
    main_module._record_pipeline_run(SimpleNamespace(_last_pipeline_ctx=ctx))

    stages = main_module._pipeline_runs[0]["stages"]
    assert stages["retrieve"]["status"] == status
    assert stages["score"]["status"] == status
