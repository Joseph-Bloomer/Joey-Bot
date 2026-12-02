"""Block git commands that can throw away uncommitted work."""
import json, re, subprocess, sys

# Optional PowerShell call operator, then git global options that can precede the subcommand.
PREFIX = r"^(?:&\s*)?git(?:\s+(?:-C\s+\S+|-c\s+\S+|--no-pager|--git-dir=\S+|--work-tree=\S+))*\s+"

# switch/checkout lose edits when moving branch, but -c/-b (new branch) carry them over safely.
# restore discards edits, except --staged which only unstages.
DANGEROUS = re.compile(
    PREFIX
    + r"(switch(?!\s+-c)|checkout(?!\s+-b)|restore(?!\s+--staged)"
    r"|reset\s+--hard|clean\s+-\w*f)"
)

# Text that is data, not commands: heredocs, PowerShell here-strings, quoted strings.
QUOTED = [
    re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?^\s*\1\s*$", re.S | re.M),  # bash heredoc
    re.compile(r"@'.*?'@|@\".*?\"@", re.S),                            # PowerShell here-string
    re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'", re.S),                 # "..." and '...'
]
SEPARATORS = re.compile(r"&&|\|\||[;|\n]")  # split chained commands

def git_commands(command):
    """Strip quoted text, split on && ; | etc., return each piece trimmed."""
    for pattern in QUOTED:
        command = pattern.sub('""', command)
    return [part.strip() for part in SEPARATORS.split(command)]

def main():
    event = json.load(sys.stdin)
    command = event.get("tool_input", {}).get("command", "")

    if any(DANGEROUS.match(part) for part in git_commands(command)):
        status = subprocess.run(["git", "status", "--porcelain"],
                                capture_output=True, text=True, cwd=event.get("cwd"))
        if status.stdout.strip():
            print("Blocked: uncommitted changes. Commit or stash first, then retry.",
                  file=sys.stderr)
            return 2
    return 0

if __name__ == "__main__":
    sys.exit(main())
