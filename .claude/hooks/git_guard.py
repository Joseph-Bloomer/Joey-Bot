"""Block git commands that can throw away uncommitted work.

Guards against accidents, not attackers: when unsure, block (exit 2).
Known gaps: a quoted path to git (& "C:\\Program Files\\Git\\bin\\git.exe" checkout ...)
and commands inside a heredoc fed to a shell (bash <<EOF ... EOF) are treated as data.
"""
import json, re, subprocess, sys

# --- Cleanup: remove text that is data, not commands (applied in this order) ---------

# Line continuations (bash "\" or PowerShell "`" before a newline): join into one line.
CONTINUATION = re.compile(r"[\\`]\r?\n")

# Bash heredocs (<<EOF ... EOF): multi-line data such as commit messages.
HEREDOC = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?.*?^\s*\1\s*$", re.S | re.M)

# PowerShell here-strings (@'...'@ and @"..."@): multi-line data.
HERE_STRING = re.compile(r"@'.*?'@|@\".*?\"@", re.S)

# Quoted code a shell will run (bash -c "...", powershell -Command '...'): keep the text.
SHELL_ARG = re.compile(r"(?<!\S)(-c|(?i:-command))\s+(?:\"((?:\\.|[^\"\\])*)\"|'([^']*)')")

# Ordinary "..." / '...' strings. They stop at a line break, so a stray apostrophe
# (e.g. "# don't") can't swallow the lines after it.
QUOTED = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'[^'\n]*'")

# --- Detection --------------------------------------------------------------------

# git itself, anywhere: bare, git.exe or a path to it; after ; & | ( { $( or VAR=value.
GIT = r"(?<![\w.-])git(?:\.exe)?"

# Global options before the subcommand (-C <path>, -P, --no-pager, --git-dir[=]<path>, ...),
# each with an optional value. Backtracking stops a value swallowing the subcommand.
GLOBAL_OPTIONS = r"(?P<options>(?:\s+-[^\s;&|)}]+(?:\s+[^\s;&|)}-][^\s;&|)}]*)?)*)"

# Subcommands that can discard work. (?![\w-]) keeps out checkout-index and the like.
SUBCOMMAND = r"\s+(?P<sub>switch|checkout|restore|reset|clean)(?![\w-])"

# The subcommand's own arguments, up to the end of that command.
ARGS = r"(?P<args>[^;&|)}\n]*)"

GIT_COMMAND = re.compile(GIT + GLOBAL_OPTIONS + SUBCOMMAND + ARGS)

# Global options that point git at another repo, whose changes the status check can't see.
OTHER_REPO_OPTION = re.compile(r"(?<!\S)(?:-C|--git-dir|--work-tree)(?![\w-])")

# Environment variables that do the same (bash GIT_DIR=..., PowerShell $env:GIT_DIR = ...).
OTHER_REPO_ENV = re.compile(r"(?<!\w)GIT_(?:DIR|WORK_TREE)\s*=")


def strip_data(command):
    """Return the command with continuations joined and non-executed text removed."""
    command = CONTINUATION.sub(" ", command)
    command = HEREDOC.sub('""', command)
    command = HERE_STRING.sub('""', command)
    command = SHELL_ARG.sub(lambda m: f"{m[1]} {m[2] if m[2] is not None else m[3]}", command)
    return QUOTED.sub('""', command)


def has_flag(args, long_name=None, short_letter=None):
    """True if args contain --long_name, or -x alone or in a bundle like -SW."""
    for token in args.split():
        if long_name and token == long_name:
            return True
        if short_letter and re.fullmatch(rf"-[A-Za-z]*{short_letter}[A-Za-z]*", token):
            return True
    return False


def discards_work(sub, args):
    """Decide, per subcommand, whether these arguments can lose uncommitted changes."""
    if sub == "switch":    # safe only when creating a new branch
        return not has_flag(args, "--create", "c")
    if sub == "checkout":  # safe only when creating a new branch
        return not has_flag(args, short_letter="b")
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

    try:
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, cwd=event.get("cwd") or None)
    except OSError as exc:
        return block(f"couldn't run git status ({exc}); blocking to be safe.")
    if status.returncode != 0:
        return block(f"git status failed ({status.stderr.strip()}); blocking to be safe.")
    if status.stdout.strip():
        return block("uncommitted changes. Commit or stash first, then retry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
