---
name: feature-branch
description: Start or finish a Joey-Bot feature branch using the standard branch → verify → pull request → merge routine.
disable-model-invocation: true
argument-hint: "start <type>/<name> | finish"
allowed-tools: PowerShell(git status *), PowerShell(git log *), PowerShell(git diff *), PowerShell(python -m pytest *), PowerShell(python -m ruff check --no-fix *), Bash(git status *), Bash(git log *), Bash(git diff *), Bash(python -m pytest *), Bash(python -m ruff check --no-fix *)
---

# Feature branch

Request: $ARGUMENTS

Branch names: `<type>/<short-kebab-name>`, or `<type>/<issue-number>-<short-kebab-name>` when the work fixes a GitHub issue.
Types: feat (new capability), fix (bug), refactor (no behaviour change), test, docs, chore (tooling, config, dependencies).
Examples: `fix/12-error-tokens`, `feat/document-intake`.

If the request is neither `start <name>` nor `finish`, show the usage line and stop.

## start <name>
1. Check the name follows the convention. If not, suggest a corrected name and wait for my answer.
2. If the current branch isn't main and has commits not in main (`git log --oneline main..HEAD`), show them and stop; ask whether to finish that branch first.
3. Run `git status --short`. If anything is uncommitted, show it and stop; ask whether to commit it on the current branch first. Never stash or discard changes.
4. `git switch main`, then `git pull --ff-only`. If the pull fails, stop and show the error.
5. If the name contains an issue number, run `gh issue view <number>` and show its title so I can confirm it's the right issue.
6. `git switch -c <name>`. Report the branch name and the commit it starts from.

## finish
1. Confirm the current branch isn't `main`. If it is, stop.
2. Run `git status --short`. If anything is uncommitted, show it, propose a commit message, and wait for my approval before committing.
3. Run `python -m pytest tests/unit -q` and `python -m ruff check --no-fix .`. If either fails, report the failures and stop. Don't fix them as part of this skill.
4. Show `git log --oneline main..HEAD` and `git diff --stat main...HEAD`.
5. Pause: ask me to run the app and check the change in the browser. Wait until I say it works.
6. Draft the pull request and show it to me before creating it:
   - Title: `<type>: <short summary>`
   - Body: What changed, Why, How it was verified (tests, ruff, manual check), and `Fixes #<number>` if the branch name has an issue number.
7. After I approve: `git push -u origin <branch>`. Write the PR body to a temporary file in the system temp directory (`$env:TEMP`; resolve it to an absolute path first), never inside the repo. Run `gh pr create --base main --title "..." --body-file <file>`, then delete the file. Give me the PR link.
8. Ask whether to merge now. Only after an explicit yes:
   1. Run `git status -sb`. If the branch is ahead of, behind, or diverged from `origin/<branch>`, or anything is uncommitted, show it and stop; ask me how to proceed. Only continue when the local branch is level with origin.
   2. `gh pr merge --squash --delete-branch`.
   3. Clean up and verify: `git fetch --prune`, then `git status -sb` (must be on `main`, level with `origin/main`), `git branch --list <branch>` (must print nothing) and `git ls-remote --heads origin <branch>` (must print nothing). Report the result of each check.

If a hook blocks any step, stop and tell me. Don't work around it.
