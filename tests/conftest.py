"""Shared by every test: no test reads RunItBack's real video list or runs git on the real RunItBack folder."""

import json

import pytest

from labeler import config, label_files


def write_video_list(path, videos=(), list_format=1):
    """Write a video list shaped like RunItBack's label_format/schemas/runitback/videos.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "list_format": list_format, "project": "RunItBack",
        "videos": [{"video_id": video_id, "reasons": list(reasons)} for video_id, reasons in videos],
    }))


@pytest.fixture(autouse=True)
def video_list(tmp_path, monkeypatch):
    """An empty video list in a temporary folder, and no check of whether it is up to date."""
    path = tmp_path / "runitback_list" / "videos.json"
    write_video_list(path)
    monkeypatch.setattr(config, "VIDEO_LIST_FILE", path)
    monkeypatch.setattr(label_files, "video_list_warning", lambda: None)
    return path
