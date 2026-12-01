"""Copy the files this repo shares with RunItBack: the label format's rules and cases, the class definitions and the class schema.

    uv run python scripts/sync_from_runitback.py            # from RunItBack's origin/main
    uv run python scripts/sync_from_runitback.py <commit>   # from another commit

RunItBack owns these files. This repo needs them where its code and its tests
can read them, and the tests cannot see RunItBack when they run on GitHub, so
they are copied into runitback_shared/. This script is the only thing that
writes there. It reads the files out of RunItBack's git history, never its
working folder, so the copy is exactly what a named commit holds, and it
records that commit and each file's hash in SOURCE.json.
tests/test_label_format.py fails if a copied file no longer matches its hash.

Never edit a copied file. If a case fails or a definition looks wrong, tell RunItBack.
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

# Path in RunItBack -> path under runitback_shared/. A folder is copied whole (its .json files).
WHAT = {
    "label_format/README.md": "LABEL_FORMAT.md",
    "label_format/cases": "cases",
    "label_format/schemas/runitback.json": "schema.json",
    "docs/SCENE_CLASSES.md": "SCENE_CLASSES.md",
}


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(config.RUNITBACK_ROOT), *args], check=True, capture_output=True).stdout


def main() -> int:
    ref = sys.argv[1] if len(sys.argv) > 1 else "origin/main"
    commit = _git("rev-parse", f"{ref}^{{commit}}").decode().strip()
    files = {}  # path under runitback_shared/ -> content
    for source, target in WHAT.items():
        names = [n for n in _git("ls-tree", "-r", "--name-only", "-z", commit, source).decode().split("\0") if n]
        if not names:
            print(f"RunItBack has no {source} at {commit}")
            return 1
        for name in names:
            if name == source:  # a single file
                files[target] = _git("show", f"{commit}:{name}")
            elif name.endswith(".json"):  # a file inside a folder
                files[f"{target}/{name[len(source) + 1:]}"] = _git("show", f"{commit}:{name}")
    copy = config.RUNITBACK_SHARED_DIR
    if copy.exists():
        shutil.rmtree(copy)
    for relative, content in files.items():
        (copy / relative).parent.mkdir(parents=True, exist_ok=True)
        (copy / relative).write_bytes(content)
    hashes = {relative: hashlib.sha256(content).hexdigest() for relative, content in sorted(files.items())}
    (copy / "SOURCE.json").write_text(json.dumps(
        {"copied_from": "RunItBack", "runitback_commit": commit, "paths": WHAT, "sha256": hashes}, indent=2) + "\n")
    print(f"copied {len(hashes)} files from RunItBack {commit[:7]} into {copy.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
