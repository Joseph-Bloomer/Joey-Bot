"""Block git commands that can throw away uncommitted work."""
import json, re, subprocess, sys

# switch/checkout lose edits when moving branch, but -c/-b (new branch) carry them over safely.
# restore discards edits, except --staged which only unstages.
DANGEROUS = re.compile(
    r"\bgit\s+(switch(?!\s+-c)|checkout(?!\s+-b)|restore(?!\s+--staged)"
    r"|reset\s+--hard|clean\s+-\w*f)"
)
from pathlib import Path
raw = sys.stdin.read()
with open(Path(__file__).with_name("guard.log"), "a", encoding="utf-8") as f:
    f.write(raw + "\n")
event = json.loads(raw)                     # the "note" from Claude Code
command = event.get("tool_input", {}).get("command", "")

if DANGEROUS.search(command):
    status = subprocess.run(["git", "status", "--porcelain"],
                            capture_output=True, text=True, cwd=event.get("cwd"))
    if status.stdout.strip():                     # anything uncommitted?
        print("Blocked: uncommitted changes. Commit or stash first, then retry.",
              file=sys.stderr)
        sys.exit(2)                               # 2 = block, message goes to Claude

sys.exit(0)                                       # 0 = allow