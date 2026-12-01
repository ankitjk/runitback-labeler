"""Refuse a commit that holds an API key, or a file this repo never commits.

    python scripts/check_secrets.py --staged   # what is about to be committed (the pre-commit hook)
    python scripts/check_secrets.py            # every tracked file (the tests workflow)

Standard library only, so it runs before anything is installed. It knows the
common key formats and nothing else: it is a net under the rule in CLAUDE.md
(keys come from environment variables only), not a replacement for it.
"""

import os
import re
import subprocess
import sys
from fnmatch import fnmatch

KEY_PATTERNS = {
    "Google API key": r"AIza[0-9A-Za-z_-]{35}",
    "Anthropic API key": r"sk-ant-[0-9A-Za-z_-]{20,}",
    "OpenAI-style API key": r"sk-(?:proj-)?[0-9A-Za-z_-]{32,}",
    "GitHub token": r"gh[pousr]_[0-9A-Za-z]{36,}",
    "AWS access key": r"AKIA[0-9A-Z]{16}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}
# The .gitignore list, checked again here because `git add -f` gets past .gitignore.
# Compared in lower case. Extracted frames are not listed: an image is not always a frame.
NEVER_COMMIT = ["models/*", "output/*", "*.mp4", "*.mov", "*.mkv", "*.webm", "*.avi", "*.onnx", "*.onnx.data", "*.pt",
                ".env", ".env.*", "claude.local.md", ".claude/settings.local.json"]


def forbidden_path(path: str) -> bool:
    path = path.lower()
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch(path, pattern) or fnmatch(name, pattern) for pattern in NEVER_COMMIT)


def added_lines(diff: str) -> str:
    """The lines a diff adds. Header lines come before the first @@; after it, every + line is content."""
    lines, in_hunk = [], False
    for line in diff.splitlines():
        if line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            lines.append(line[1:])
    return "\n".join(lines)


def find_keys(text: str) -> list[tuple[str, str]]:
    """(kind, the first characters of the match) for each key-like string. The whole key is never returned."""
    return [(kind, match.group()[:8] + "...") for kind, pattern in KEY_PATTERNS.items()
            for match in re.finditer(pattern, text)]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, errors="replace").stdout


def problems(staged: bool) -> list[str]:
    # -z gives the names as they are; without it git puts quotes round an unusual name.
    if staged:
        names = _git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR")
    else:
        names = _git("ls-files", "-z")
    paths = [name for name in names.split("\0") if name]
    found = [f"{path}: this repo never commits this file" for path in paths if forbidden_path(path)]
    for path in paths:
        if staged:  # only the lines being added, so an old line is not reported at every commit
            # --text: a file git takes for binary is still read as lines.
            text = added_lines(_git("diff", "--cached", "--text", "-U0", "--", path))
        else:
            try:
                with open(path, errors="replace") as f:
                    text = f.read()
            except OSError as error:
                found.append(f"{path}: could not be read to scan it ({error.strerror})")
                continue
        found += [f"{path}: looks like a {kind} ({start})" for kind, start in find_keys(text)]
    return found


def main() -> int:
    os.chdir(_git("rev-parse", "--show-toplevel").strip())  # git's file names are relative to the top folder
    found = problems(staged="--staged" in sys.argv[1:])
    if not found:
        return 0
    print("Refused:")
    for line in found:
        print(f"  {line}")
    print("Anything committed stays in git history. Take it out of the commit; revoke a key if it was real.")
    print("If this is a false alarm, commit with --no-verify and say why in the message.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
