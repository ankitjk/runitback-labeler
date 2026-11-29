"""Finding a video's hand-label file in RunItBack. Read-only: nothing here writes.

RunItBack keeps hand labels in two folders. A training video's file is in
raw_labels/. A gold video's file is in gold_labels/ and says "role": "gold":
gold videos are test data only, hand-labelled before any draft of them exists,
and never trained on. A video is one or the other, never both.
"""

import json

from labeler import config
from labeler.guardrails import check_video_id

TRAINING = "training"
GOLD = "gold"


def _read(path, video_id: str) -> dict:
    data = json.loads(path.read_text())
    # The id inside the file must be exactly the one asked for. A file system that
    # ignores letter case would otherwise open "ABC.json" for "abc", and every
    # check that compares video ids afterwards would be comparing the wrong one.
    if not isinstance(data, dict) or data.get("video_id") != video_id:
        raise ValueError(f"the label file {path.name} is not a label file for {video_id!r}")
    return data


def load(video_id: str) -> tuple[dict, str]:
    """Return (the video's label file, its role). Refuses a video whose role is not clear."""
    check_video_id(video_id)
    training_file = config.GROUND_TRUTH_DIR / f"{video_id}.json"
    gold_file = config.GOLD_LABELS_DIR / f"{video_id}.json"
    if training_file.is_file() and gold_file.is_file():
        raise ValueError(f"{video_id!r} has both training and gold labels; a video must be one or the other")
    if gold_file.is_file():
        data = _read(gold_file, video_id)
        if data.get("role") != GOLD:
            raise ValueError(f"the label file for {video_id!r} is in the gold folder but does not say role \"gold\"")
        return data, GOLD
    if training_file.is_file():
        data = _read(training_file, video_id)
        if data.get("role") == GOLD:
            raise ValueError(f"the label file for {video_id!r} says role \"gold\" but is in the training folder")
        return data, TRAINING
    raise ValueError(f"no game list for {video_id!r}")


def find_game(data: dict, video_id: str, game_number: int) -> dict:
    for game in data.get("games", []):
        if game.get("game_number") == game_number:
            return game
    raise ValueError(f"video {video_id!r} has no game {game_number!r}")
