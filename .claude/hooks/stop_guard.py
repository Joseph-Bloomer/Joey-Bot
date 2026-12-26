"""When Claude says it's finished, run the unit tests. If they fail, send it back."""
import json
import os
import subprocess
import sys

from project_python import project_python

event = json.load(sys.stdin)

# Loop guard: if this hook already sent Claude back once, let it stop this time.
if event.get("stop_hook_active"):
    sys.exit(0)

project = os.environ.get("CLAUDE_PROJECT_DIR", event.get("cwd", "."))

# Only bother if Python files have changed (so plain chat replies stay fast).
changed = subprocess.run(["git", "status", "--porcelain"],
                         cwd=project, capture_output=True, text=True, check=False).stdout
if not any(line.rstrip().endswith(".py") for line in changed.splitlines()):
    sys.exit(0)

try:
    result = subprocess.run(
        [project_python(project), "-m", "pytest", "tests/unit", "-q", "--no-header"],
        cwd=project, capture_output=True, text=True, check=False, timeout=150)
except subprocess.TimeoutExpired:
    sys.exit(0)

if result.returncode != 0:
    # stderr explains the case where pytest itself could not start
    print("You're not finished: unit tests are failing.\n"
          f"{result.stdout[-2000:]}{result.stderr[-1000:]}", file=sys.stderr)
    sys.exit(2)          # Claude carries on working instead of stopping
sys.exit(0)