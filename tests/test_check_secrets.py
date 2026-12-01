"""The key scan that runs before every commit and in the tests workflow."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_secrets", Path(__file__).resolve().parent.parent / "scripts" / "check_secrets.py")
check_secrets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_secrets)

# Built at run time, so this file holds nothing that looks like a key.
FAKE_GOOGLE_KEY = "AIza" + "x" * 35
FAKE_GITHUB_TOKEN = "ghp_" + "A1" * 18


def test_a_key_is_found_and_never_shown_whole():
    found = check_secrets.find_keys(f'GEMINI_API_KEY = "{FAKE_GOOGLE_KEY}"\ntoken: {FAKE_GITHUB_TOKEN}\n')
    assert [kind for kind, _ in found] == ["Google API key", "GitHub token"]
    assert all(len(start) == 11 and start.endswith("...") for _, start in found)


def test_ordinary_text_is_not_a_key():
    assert check_secrets.find_keys("export GEMINI_API_KEY=...  # from your keychain, not a file\nsha256 378f83997b68b370") == []


def test_files_this_repo_never_commits_are_refused_by_path():
    for path in ("output/XUkRx6CpL04_g3_draft.json", "models/heldout_g3/class_mapping.json", "clip.mp4",
                 "some/folder/scene_classifier.onnx", ".env", ".env.local", "CLAUDE.local.md", "Clip.MP4",
                 "caf\u00e9.mov"):
        assert check_secrets.forbidden_path(path), path
    for path in ("labeler/server.py", "docs/DRAFT_FORMAT.md", "CLAUDE.md", "tests/test_server.py"):
        assert not check_secrets.forbidden_path(path), path


def test_only_added_lines_are_read_from_a_diff_and_none_is_dropped():
    diff = "\n".join(["diff --git a/x.py b/x.py", "--- a/x.py", "+++ b/x.py", "@@ -1 +1,3 @@",
                      "-removed", "+added", "+++ a line that itself starts with two plus signs", " context"])
    assert check_secrets.added_lines(diff) == "added\n++ a line that itself starts with two plus signs"


def test_a_staged_file_with_an_unusual_name_is_still_scanned(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "caf\u00e9 notes.txt").write_text(f"key = {FAKE_GOOGLE_KEY}\n")
    (tmp_path / "caf\u00e9.mp4").write_bytes(b"\x00\x01 not a real video")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\n" + FAKE_GITHUB_TOKEN.encode() + b"\n")
    subprocess.run(["git", "add", "-A"], check=True)
    found = "\n".join(check_secrets.problems(staged=True))
    assert "notes.txt: looks like a Google API key" in found
    assert ".mp4: this repo never commits this file" in found
    assert "blob.bin: looks like a GitHub token" in found


def test_no_tracked_file_holds_a_key():
    assert check_secrets.problems(staged=False) == []
