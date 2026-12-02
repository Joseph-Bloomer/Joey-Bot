"""git_guard hook tests: run the real hook in a subprocess against throwaway git repos.

Each test builds its own repo under tmp_path, so results never depend on the real
working tree. Exit code 2 = blocked, 0 = allowed (Claude Code's hook contract).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[2] / ".claude" / "hooks" / "git_guard.py"
BLOCKED, ALLOWED = 2, 0


def _env(ceiling):
    """Environment without GIT_* vars, and git can't search above `ceiling`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(ceiling)
    return env


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, env=_env(repo.parent), check=True, capture_output=True)


def run_hook(cwd, command=None, raw=None):
    stdin = raw if raw is not None else json.dumps(
        {"tool_input": {"command": command}, "cwd": str(cwd)})
    return subprocess.run(
        [sys.executable, str(HOOK)], input=stdin, cwd=cwd, env=_env(cwd.parent),
        capture_output=True, text=True, timeout=30)


def assert_exit(result, expected, command):
    assert result.returncode == expected, (
        f"{command!r}: expected exit {expected}, got {result.returncode}\n"
        f"stderr: {result.stderr}")


@pytest.fixture
def clean_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "app.py").write_text("x = 1\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


@pytest.fixture
def dirty_repo(clean_repo):
    (clean_repo / "app.py").write_text("x = 2\n")
    return clean_repo


@pytest.fixture
def not_a_repo(tmp_path):
    folder = tmp_path / "plain"
    folder.mkdir()
    return folder


# Discard uncommitted work when the tree is dirty; harmless when it is clean.
BLOCK_WHEN_DIRTY = [
    # review 1: inside a block or subshell
    "git status; if ($?) { git checkout main }",
    "(git checkout main)",
    "echo $(git checkout main)",
    # review 2: quoted argument run by a shell
    'bash -c "git checkout main"',
    'powershell -Command "git checkout main"',
    "sh -c 'git reset --hard'",
    # review 3: stray apostrophe on an earlier line
    "# don't lose work\ngit checkout main\necho 'x'",
    # review 4: single & (background)
    "sleep 1 & git checkout main",
    # review 5: git.exe or a path to git
    "git.exe checkout main",
    "/usr/bin/git checkout main",
    # review 6: global options before the subcommand
    "git -P checkout main",
    "git --paginate restore app.py",
    "git --no-pager restore app.py",
    "& git reset --hard",
    # review 7: line continuations
    "git \\\n checkout main",
    "git `\n checkout main",
    # review 9: restore that also touches the working tree
    "git restore --staged --worktree app.py",
    "git restore -SW app.py",
    # baseline
    "git checkout main",
    "git checkout -- app.py",
    "git restore app.py",
    "git add . && git switch main",
    "git reset --hard",
    "git reset HEAD --hard",
    "git clean -fd",
    "git clean -d -f",
]

# review 8: target another repo, so the status check can't vouch for it.
BLOCK_ALWAYS = [
    "git -C ../other checkout main",
    "git -C . checkout main",
    "git --git-dir .git checkout main",
    "git --git-dir=.git reset --hard",
    "git --work-tree=. restore app.py",
    "GIT_DIR=.git git checkout main",
]

ALLOW_WHEN_DIRTY = [
    'git commit -m "don\'t git reset --hard"',
    "git commit -m @'\nfix: stop git checkout main from losing work\n'@",
    "git commit -F - <<'EOF'\nfix: never git reset --hard\nEOF",
    "git switch -c x",
    "git checkout -b x",
    "git restore --staged app.py",
    "git restore -S app.py",
    "git checkout-index -a",
    "git status",
    "git log --oneline",
]


@pytest.mark.parametrize("command", BLOCK_WHEN_DIRTY)
def test_blocks_when_dirty(dirty_repo, command):
    assert_exit(run_hook(dirty_repo, command), BLOCKED, command)


@pytest.mark.parametrize("command", BLOCK_WHEN_DIRTY)
def test_allows_when_clean(clean_repo, command):
    assert_exit(run_hook(clean_repo, command), ALLOWED, command)


@pytest.mark.parametrize("command", BLOCK_ALWAYS)
def test_blocks_other_repo_even_when_clean(clean_repo, command):
    assert_exit(run_hook(clean_repo, command), BLOCKED, command)


@pytest.mark.parametrize("command", ALLOW_WHEN_DIRTY)
def test_allows_safe_commands_when_dirty(dirty_repo, command):
    assert_exit(run_hook(dirty_repo, command), ALLOWED, command)


@pytest.mark.parametrize("raw", ["not json", "{}", '{"tool_input": {}}'])
def test_blocks_malformed_input(clean_repo, raw):
    assert_exit(run_hook(clean_repo, raw=raw), BLOCKED, raw)


def test_blocks_when_git_status_fails(not_a_repo):
    assert_exit(run_hook(not_a_repo, "git checkout main"), BLOCKED, "git checkout main")
