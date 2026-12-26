"""After Claude edits a Python file, report ruff findings for it. Never modifies the file.

Exit codes (Claude Code hook contract):
  0  not a .py file, or ruff found nothing
  2  ruff found problems: they go to stderr, so Claude sees them and fixes them
  1  ruff itself could not run: said on stderr, but the edit is not blocked
     (a broken linter shouldn't stop edits)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from project_python import project_python


def main() -> int:
    try:
        event = json.load(sys.stdin)
        edited = Path(event.get("tool_input", {}).get("file_path", ""))
    except (ValueError, AttributeError, TypeError) as exc:
        print(f"lint_guard: unreadable hook input, ruff not run: {exc}", file=sys.stderr)
        return 1

    if edited.suffix != ".py" or not edited.is_file():
        return 0                                  # only lint Python files that exist

    project = Path(os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ".")
    # --no-fix: report only, even if a config sets fix = true.
    # --force-exclude: honour ruff.toml excludes for a path passed explicitly.
    cmd = [project_python(project), "-m", "ruff", "check", "--no-fix", "--force-exclude",
           "--output-format", "concise", str(edited)]
    try:
        result = subprocess.run(cmd, cwd=project, capture_output=True, text=True,
                                check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"lint_guard: ruff failed to run: {exc}", file=sys.stderr)
        return 1

    if result.returncode == 0:
        return 0
    # ruff exits 1 for findings, but so does `python -m ruff` when ruff isn't
    # installed; only findings print anything to stdout.
    if result.returncode == 1 and result.stdout.strip():
        print(f"ruff found problems in {edited.name} (file not changed; fix them):\n"
              f"{result.stdout.strip()[-4000:]}", file=sys.stderr)
        return 2
    detail = (result.stderr or result.stdout).strip()[-1000:]
    print(f"lint_guard: ruff failed to run (exit {result.returncode}): {detail}",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
