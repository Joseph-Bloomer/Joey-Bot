"""Pattern tests for the git_guard hook. Checks matching only; never runs git."""
import importlib.util
from pathlib import Path

import pytest

HOOK_PATH = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "git_guard.py"
_spec = importlib.util.spec_from_file_location("git_guard", HOOK_PATH)
git_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(git_guard)


def is_blocked(command):
    return any(git_guard.DANGEROUS.match(part) for part in git_guard.git_commands(command))


BLOCKED = [
    "git checkout main",
    "git -C . checkout main",
    "& git reset --hard",
    "git --no-pager restore app.py",
    "git add . && git switch main",
    "git clean -fd",
]

ALLOWED = [
    "git switch -c feat/x",
    "git checkout -b feat/x",
    "git restore --staged app.py",
    "git commit -m \"don't git reset --hard\"",
    "git commit -m @'\nfix: stop git checkout main from losing work\n'@",
    "git status",
]


@pytest.mark.parametrize("command", BLOCKED)
def test_blocked(command):
    assert is_blocked(command)


@pytest.mark.parametrize("command", ALLOWED)
def test_allowed(command):
    assert not is_blocked(command)
