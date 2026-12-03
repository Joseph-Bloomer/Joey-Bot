"""Block git commands that can throw away uncommitted work.

Scope: catches destructive git commands written directly in the command text,
including inside quotes, subshells, shell -c arguments and here-documents fed to a
shell. It does not catch commands built at runtime (variables, aliases,
Invoke-Expression on a constructed string) or run from a script file, and is not
meant to: it guards against accidents, not attackers. When unsure, it blocks (exit 2).

Known gaps:
- git aliases (git co main) and git reached through a variable or function ($git checkout)
- commands inside a script file (bash reset.sh, .\\reset.ps1)
- commands assembled from pieces at runtime (eval "git $sub main", iex $cmd)

Accepted over-blocking: text that merely mentions a dangerous command (echo, grep,
--body/--title arguments) is blocked when the tree is dirty. Commit messages
(-m/--message, quoted here-documents, here-strings) are treated as data.
"""
import json
import re
import subprocess
import sys

# --- Cleanup: remove only text that is certainly data ------------------------------

# Shells that run what they are fed (heredoc input, a piped here-string).
SHELL = r"(?<![\w-])(?:bash|sh|zsh|dash|ksh|pwsh|powershell|cmd)(?:\.exe)?(?![\w-])"

# $(...) or a backtick: the shell runs it even inside double quotes or an unquoted heredoc.
SUBSTITUTION = re.compile(r"\$\(|`")

# A heredoc: opening line (kept, it is a command), body (data unless run), terminator.
HEREDOC = re.compile(
    r"^(?P<opening>[^\n]*?)<<-?[ \t]*(?P<quote>['\"]?)(?P<word>\w+)(?P=quote)(?P<rest>[^\n]*)\n"
    r"(?P<body>.*?)^[ \t]*(?P=word)[ \t]*$", re.DOTALL | re.MULTILINE)

# PowerShell here-strings: @'...'@ is literal, @"..."@ expands $(...); either may be piped on.
HERE_STRING = re.compile(r"@(?P<quote>['\"])\n?(?P<body>.*?)(?P=quote)@(?P<after>[^\n]*)", re.DOTALL)

# The quoted argument of a commit message flag (-m, -am, --message): data unless it substitutes.
MESSAGE_ARG = re.compile(r"(?<!\S)(?P<flag>-[a-z]*m|--message)(?P<sep>\s+|=)"
                         r"(?P<arg>\"(?:\\.|[^\"\\])*\"|'[^']*')")

# Line continuations (bash "\" or PowerShell "`" before a newline): join into one line.
CONTINUATION = re.compile(r"[\\`]\r?\n")

# --- Detection --------------------------------------------------------------------

# git itself, anywhere: bare, quoted ("git"), git.exe or a path to it, after any separator.
GIT = r"(?<![\w.-])git(?:\.exe)?[\"']?"

# Global options before the subcommand (-C <path>, -P, --no-pager, --git-dir[=]<path>, ...),
# each with an optional (possibly quoted) value. Backtracking stops a value swallowing
# the subcommand.
GLOBAL_OPTIONS = (r"(?P<options>(?:\s+-[^\s;&|)}]+"
                  r"(?:\s+(?:\"[^\"]*\"|'[^']*'|[^\s;&|)}-][^\s;&|)}]*))?)*)")

# Subcommands that can discard work. (?![\w-]) keeps out checkout-index and the like.
SUBCOMMAND = r"\s+(?P<sub>switch|checkout|restore|reset|clean)(?![\w-])"

# The subcommand's own arguments, up to the end of that command.
ARGS = r"(?P<args>[^;&|)}\n]*)"

GIT_COMMAND = re.compile(GIT + GLOBAL_OPTIONS + SUBCOMMAND + ARGS)

# Global options that point git at another repo, whose changes the status check can't see.
OTHER_REPO_OPTION = re.compile(r"(?<!\S)(?:-C|--git-dir|--work-tree)(?![\w-])")

# Environment variables that do the same (bash GIT_DIR=..., PowerShell $env:GIT_DIR = ...).
OTHER_REPO_ENV = re.compile(r"(?<!\w)GIT_(?:DIR|WORK_TREE)\s*=")

# Directory changes: a later git command may run in a repo the status check never sees.
CHANGE_DIR = re.compile(r"(?i)(?<![\w-])(?:cd|chdir|pushd|push-location|set-location|sl)(?![\w-])")


def _heredoc(m):
    run_by_shell = re.search(SHELL, m["opening"])
    expands = not m["quote"] and SUBSTITUTION.search(m["body"])
    if run_by_shell or expands:
        return m[0]
    return f'{m["opening"]}<<""{m["rest"]}\n'


def _here_string(m):
    piped_to_shell = re.search(r"\|\s*" + SHELL, m["after"])
    expands = m["quote"] == '"' and SUBSTITUTION.search(m["body"])
    if piped_to_shell or expands:
        return m[0]
    return '""' + m["after"]


def _message(m):
    if m["arg"].startswith('"') and SUBSTITUTION.search(m["arg"]):
        return m[0]
    return f'{m["flag"]}{m["sep"]}""'


def strip_data(command):
    """Remove text that is certainly data, then join line continuations."""
    command = HEREDOC.sub(_heredoc, command)
    command = HERE_STRING.sub(_here_string, command)
    command = MESSAGE_ARG.sub(_message, command)
    return CONTINUATION.sub(" ", command)


def has_flag(args, long_name=None, short_letter=None):
    """True if args contain --long_name, or -x alone or in a bundle like -SW.
    Quotes are ignored, so --hard' at the end of sh -c 'git reset --hard' still counts."""
    for token in (t.strip("\"'") for t in args.split()):
        if long_name and token == long_name:
            return True
        if short_letter and re.fullmatch(rf"-[A-Za-z]*{short_letter}[A-Za-z]*", token):
            return True
    return False


def discards_work(sub, args):
    """Decide, per subcommand, whether these arguments can lose uncommitted changes."""
    forced = has_flag(args, "--force", "f") or has_flag(args, "--discard-changes")
    if sub == "switch":    # safe only when creating a new branch without forcing
        return forced or not has_flag(args, "--create", "c")
    if sub == "checkout":  # safe only when creating a new branch without forcing
        return forced or not has_flag(args, short_letter="b")
    if sub == "restore":   # safe only when it touches the index alone
        staged_only = has_flag(args, "--staged", "S") and not has_flag(args, "--worktree", "W")
        return not staged_only
    if sub == "reset":
        return has_flag(args, "--hard")
    if sub == "clean":
        return has_flag(args, "--force", "f")
    return True


def block(message):
    print(f"Blocked: {message}", file=sys.stderr)
    return 2


def main():
    try:
        event = json.load(sys.stdin)
        command = event["tool_input"]["command"]
        if not isinstance(command, str):
            raise TypeError("command is not a string")
    except (ValueError, KeyError, TypeError) as exc:
        return block(f"git_guard couldn't read the hook input ({exc}); blocking to be safe.")

    text = strip_data(command)
    risky = [m for m in GIT_COMMAND.finditer(text) if discards_work(m["sub"], m["args"])]
    if not risky:
        return 0

    if any(OTHER_REPO_OPTION.search(m["options"]) for m in risky) or OTHER_REPO_ENV.search(text):
        return block("this git command targets another repo (-C, --git-dir, --work-tree or "
                     "GIT_DIR), so its uncommitted changes can't be checked. Ask the user first.")
    first_risky = risky[0].start()
    if any(m.start() < first_risky for m in CHANGE_DIR.finditer(text)):
        return block("this command changes directory before a destructive git command, so the "
                     "target repo's uncommitted changes can't be checked. Ask the user first.")

    try:
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, check=False, cwd=event.get("cwd") or None)
    except OSError as exc:
        return block(f"couldn't run git status ({exc}); blocking to be safe.")
    if status.returncode != 0:
        return block(f"git status failed ({status.stderr.strip()}); blocking to be safe.")
    if status.stdout.strip():
        return block("uncommitted changes. Commit or stash first, then retry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
