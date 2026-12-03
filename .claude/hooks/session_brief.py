"""At session start, give Claude a short briefing on the repo state."""
import http.client
import subprocess
import urllib.request


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()

branch = run("git", "branch", "--show-current")
status = run("git", "status", "--short") or "clean"
recent = run("git", "log", "-3", "--oneline")

try:
    urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
    ollama = "running"
except (OSError, http.client.HTTPException):
    ollama = "NOT running (the app and anything needing models will fail)"

print(f"Branch: {branch}\nUncommitted:\n{status}\n"
      f"Recent commits:\n{recent}\nOllama: {ollama}")