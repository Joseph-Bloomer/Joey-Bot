"""Hooks must run pytest and ruff with the project's .venv, not the Python on PATH."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[2] / ".claude" / "hooks"

spec = importlib.util.spec_from_file_location("project_python", HOOKS / "project_python.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("relative", ["Scripts/python.exe", "bin/python"])
def test_prefers_the_project_venv(tmp_path, relative):
    python = tmp_path / ".venv" / relative
    python.parent.mkdir(parents=True)
    python.touch()
    assert module.project_python(tmp_path) == str(python)


def test_falls_back_to_the_current_python(tmp_path):
    assert module.project_python(tmp_path) == sys.executable


@pytest.mark.parametrize(("body", "code"), [("assert True", 0), ("assert False", 2)])
def test_test_guard_reports_the_real_result(tmp_path, body, code):
    test_file = tmp_path / "tests" / "unit" / "test_sample.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(f"def test_sample():\n    {body}\n")
    result = subprocess.run(
        [sys.executable, str(HOOKS / "test_guard.py")], cwd=tmp_path,
        input=json.dumps({"tool_input": {"file_path": str(test_file)}}),
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(tmp_path)},
        capture_output=True, text=True, check=False, timeout=60)
    assert result.returncode == code, result.stderr
    assert ("1 failed" in result.stderr) is (code == 2)
