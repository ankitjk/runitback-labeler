"""Whether the video list in the RunItBack folder is up to date, checked against a made-up git checkout."""

import subprocess

import pytest

from conftest import write_video_list
from labeler import config, label_files

# tests/conftest.py switches this check off for every test, so keep the real one.
real_warning = label_files.video_list_warning

IN_REPO = "label_format/schemas/runitback/videos.json"


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A git checkout holding a video list, with that commit recorded as origin/main."""
    folder = tmp_path / "checkout"
    write_video_list(folder / IN_REPO, [("BENCHvideo1", ["benchmark"])])
    git(folder, "init", "-q")
    git(folder, "add", ".")
    git(folder, "commit", "-q", "-m", "the list")
    git(folder, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.setattr(config, "VIDEO_LIST_FILE", folder / IN_REPO)
    return folder


def test_no_warning_when_the_list_matches_the_one_on_main(checkout):
    assert real_warning() is None
    assert label_files.video_list_reasons() == {"BENCHvideo1": {"benchmark"}}


def test_a_warning_when_main_has_a_different_list(checkout):
    # GitHub's main gained a benchmark video that this folder has not pulled.
    write_video_list(checkout / IN_REPO, [("BENCHvideo1", ["benchmark"]), ("BENCHvideo2", ["benchmark"])])
    git(checkout, "commit", "-q", "-am", "one more benchmark video")
    git(checkout, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(checkout, "reset", "-q", "--hard", "HEAD~1")
    assert "differs" in real_warning() and "origin/main" in real_warning()
    assert set(label_files.video_list_reasons()) == {"BENCHvideo1"}  # the folder's list is the one used


def test_a_list_that_differs_only_in_layout_is_the_same_list(checkout):
    path = checkout / IN_REPO
    path.write_text(path.read_text() + "\n\n")
    assert real_warning() is None


def test_a_warning_when_the_folder_has_no_record_of_main(checkout):
    git(checkout, "update-ref", "-d", "refs/remotes/origin/main")
    assert "could not check" in real_warning() and "origin/main" in real_warning()


def test_a_warning_when_the_list_is_not_in_a_git_checkout(tmp_path, monkeypatch):
    path = tmp_path / "plain_folder" / "videos.json"
    write_video_list(path)
    monkeypatch.setattr(config, "VIDEO_LIST_FILE", path)
    assert "not in a git checkout" in real_warning()


def test_the_check_changes_nothing_in_the_checkout(checkout):
    before = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain=v2", "--branch"], capture_output=True).stdout
    real_warning()
    after = subprocess.run(["git", "-C", str(checkout), "status", "--porcelain=v2", "--branch"], capture_output=True).stdout
    assert before == after
