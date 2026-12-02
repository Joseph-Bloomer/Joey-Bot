"""Block git commands that can throw away uncommitted work."""
import json, re, subprocess, sys

DANGEROUS = re.compile(r"\bgit\s+(checkout|switch|reset\s+--hard|clean\s+-\w*f)")

event = json.load(sys.stdin)                      # the "note" from Claude Code
command = event.get("tool_input", {}).get("command", "")

if DANGEROUS.search(command):
    status = subprocess.run(["git", "status", "--porcelain"],
                            capture_output=True, text=True, cwd=event.get("cwd"))
    if status.stdout.strip():                     # anything uncommitted?
        print("Blocked: uncommitted changes. Commit or stash first, then retry.",
              file=sys.stderr)
        sys.exit(2)                               # 2 = block, message goes to Claude

sys.exit(0)                                       # 0 = allow