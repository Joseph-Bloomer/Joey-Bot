"""After Claude edits a Python file, run that file's unit tests."""
import json
import os
import subprocess
import sys
from pathlib import Path

event = json.load(sys.stdin)
edited = Path(event.get("tool_input", {}).get("file_path", ""))
project = Path(os.environ.get("CLAUDE_PROJECT_DIR", event.get("cwd", ".")))

if edited.suffix != ".py":
    sys.exit(0)                                   # only care about Python

# reranker.py -> tests/unit/test_reranker.py; an edited test file runs itself
test_file = edited if edited.name.startswith("test_") else \
    project / "tests" / "unit" / f"test_{edited.stem}.py"
if not test_file.exists():
    sys.exit(0)                                   # no matching tests: stay quiet

try:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-x", "-q", "--no-header"],
        cwd=project, capture_output=True, text=True, check=False, timeout=90)
except subprocess.TimeoutExpired:
    sys.exit(0)                                   # don't block on a hung test run

if result.returncode != 0:
    print(f"{test_file.name} failed after your edit:\n{result.stdout[-2000:]}",
          file=sys.stderr)
    sys.exit(2)                                   # Claude sees the failure and fixes it
sys.exit(0)