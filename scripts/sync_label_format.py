"""Copy RunItBack's shared label-format cases into this repo.

    uv run python scripts/sync_label_format.py            # from RunItBack's origin/main
    uv run python scripts/sync_label_format.py <commit>   # from another commit

RunItBack fixes label format 1 as data files (its label_format/cases/), and
every tool that reads or writes label files runs them. The tests here cannot
see RunItBack when they run on GitHub, so the cases are copied into
tests/label_format_cases/. This script is the only thing that writes there.
It reads the cases out of RunItBack's git history, never its working folder,
so the copy is exactly what a named commit holds, and it records that commit
and each file's hash in SOURCE.json. tests/test_label_format.py fails if the
copy no longer matches those hashes.

The cases are RunItBack's. If one fails here, do not edit it: tell RunItBack.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from labeler import config  # noqa: E402

CASES_IN_RUNITBACK = "label_format/cases"
COPY = REPO_ROOT / "tests" / "label_format_cases"


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(config.RUNITBACK_ROOT), *args], check=True, capture_output=True).stdout


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    commit = _git("rev-parse", f"{ref}^{{commit}}").decode().strip()
    names = [n for n in _git("ls-tree", "-r", "--name-only", "-z", commit, CASES_IN_RUNITBACK).decode().split("\0")
             if n.endswith(".json")]
    if not names:
        print(f"no cases under {CASES_IN_RUNITBACK} at {commit}")
        return 1
    if COPY.exists():
        shutil.rmtree(COPY)
    hashes = {}
    for name in sorted(names):
        content = _git("show", f"{commit}:{name}")
        relative = name[len(CASES_IN_RUNITBACK) + 1:]
        target = COPY / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[relative] = hashlib.sha256(content).hexdigest()
    (COPY / "SOURCE.json").write_text(json.dumps(
        {"copied_from": "RunItBack label_format/cases", "runitback_commit": commit, "sha256": hashes}, indent=2) + "\n")
    print(f"copied {len(hashes)} cases from RunItBack {commit[:7]} into {COPY.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
