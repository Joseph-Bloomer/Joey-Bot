"""lint_guard hook tests: run the real hook in a subprocess on throwaway files.

Exit code 2 = findings reported (blocks), 0 = clean or not applicable,
1 = ruff could not run (reported, non-blocking).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "lint_guard.py"
FINDINGS, CLEAN, LINTER_BROKEN = 2, 0, 1

DIRTY = "import os\n\n\ndef f():\n    return 1\n"     # F401 unused import
TIDY = "def f():\n    return 1\n"


def run_hook(project, file_path=None, raw=None, extra_env=None):
    stdin = raw if raw is not None else json.dumps(
        {"tool_input": {"file_path": str(file_path)}, "cwd": str(project)})
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(project), **(extra_env or {})}
    return subprocess.run(
        [sys.executable, str(HOOK)], input=stdin, cwd=project, env=env,
        capture_output=True, text=True, check=False, timeout=60)


@pytest.fixture
def project(tmp_path):
    # fix = true proves the hook's --no-fix wins over config
    (tmp_path / "ruff.toml").write_text("fix = true\n")
    return tmp_path


def test_clean_file_passes(project):
    f = project / "tidy.py"
    f.write_text(TIDY)
    result = run_hook(project, f)
    assert result.returncode == CLEAN
    assert result.stderr == ""


def test_findings_are_reported_and_file_untouched(project):
    f = project / "dirty.py"
    f.write_bytes(DIRTY.encode())
    result = run_hook(project, f)
    assert result.returncode == FINDINGS
    assert "F401" in result.stderr
    assert f.read_bytes() == DIRTY.encode()


@pytest.mark.parametrize("name", ["notes.md", "data.json", "script.pyc"])
def test_non_python_files_ignored(project, name):
    f = project / name
    f.write_text(DIRTY)
    assert run_hook(project, f).returncode == CLEAN


def test_missing_file_ignored(project):
    assert run_hook(project, project / "gone.py").returncode == CLEAN


@pytest.mark.parametrize("raw", ["not json", "[]", '{"tool_input": null}',
                                 '{"tool_input": {"file_path": null}}'])
def test_bad_input_does_not_block(project, raw):
    result = run_hook(project, raw=raw)
    assert result.returncode == LINTER_BROKEN
    assert "lint_guard" in result.stderr


def _fake_ruff(tmp_path, init="", main=""):
    """A fake `ruff` package that shadows the real one via PYTHONPATH."""
    pkg = tmp_path / "fake" / "ruff"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(init)
    (pkg / "__main__.py").write_text(main)
    return {"PYTHONPATH": str(pkg.parent)}


def test_ruff_not_installed_does_not_block(project):
    # `python -m ruff` exits 1 here too, but with nothing on stdout
    env = _fake_ruff(project, init="raise ImportError('No module named ruff')\n")
    f = project / "dirty.py"
    f.write_text(DIRTY)
    result = run_hook(project, f, extra_env=env)
    assert result.returncode == LINTER_BROKEN
    assert "ruff failed to run" in result.stderr


def test_ruff_internal_error_does_not_block(project):
    env = _fake_ruff(project, main="import sys\nsys.stderr.write('panic')\nsys.exit(2)\n")
    f = project / "dirty.py"
    f.write_text(DIRTY)
    result = run_hook(project, f, extra_env=env)
    assert result.returncode == LINTER_BROKEN
    assert "panic" in result.stderr
