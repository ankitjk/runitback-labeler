"""Finding a video's hand-label file, and its label skeleton, in RunItBack. Read-only: nothing here writes.

RunItBack keeps hand labels in two folders. A training video's file is in
raw_labels/. A gold video's file is in gold_labels/ and says "role": "gold":
gold videos are test data only, hand-labelled before any draft of them exists,
and never trained on. A video is one or the other, never both.

RunItBack also lists the videos that must not be labelled as training data.
A training video is never drafted if that list calls it a benchmark video or
a gold video, or gives it a reason this code does not know.
"""

import json
import subprocess
from pathlib import Path

from labeler import config
from labeler.guardrails import check_video_id

TRAINING = "training"
GOLD = "gold"
# The reasons in RunItBack's video list that this code knows. Its format says a
# tool treats a reason it does not know as blocking.
BENCHMARK = "benchmark"  # RunItBack's detection is measured on the video: never drafted as training
LABELLED = "labelled"    # already hand-labelled: drafted on purpose, to score the draft against the labels
KNOWN_REASONS = {BENCHMARK, LABELLED, GOLD}  # a gold video's role comes from its gold label file


class NoLabelFile(ValueError):
    """The video has no hand-label file (and, from resolve_game, no skeleton either)."""


def _read(path, video_id: str) -> dict:
    data = json.loads(path.read_text())
    # The id inside the file must be exactly the one asked for. A file system that
    # ignores letter case would otherwise open "ABC.json" for "abc", and every
    # check that compares video ids afterwards would be comparing the wrong one.
    if not isinstance(data, dict) or data.get("video_id") != video_id:
        raise ValueError(f"the label file {path.name} is not a label file for {video_id!r}")
    # The oldest files call a segment's class `scene_class`. Label format 1 says
    # to read it and write `class`. Nothing else in the file is touched: unknown
    # fields stay, and no number is rounded. If a segment has both keys,
    # `class` wins, as in RunItBack's own reader.
    games = data.get("games")
    for game in games if isinstance(games, list) else []:
        labels = game.get("labels") if isinstance(game, dict) else None
        for label in labels if isinstance(labels, list) else []:
            if isinstance(label, dict) and "scene_class" in label:
                legacy = label.pop("scene_class")
                label.setdefault("class", legacy)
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
    raise NoLabelFile(f"no game list for {video_id!r}")


def load_skeleton(video_id: str) -> dict | None:
    """The video's label skeleton, or None if it has none. Refuses one this code cannot trust.

    A skeleton lists a video's games as RunItBack's detection found them, with
    no labels. Its bounds are proposals: nobody has confirmed them.
    """
    check_video_id(video_id)
    path = config.SKELETONS_DIR / f"{video_id}.json"
    if not path.is_file():
        return None
    data = _read(path, video_id)
    if data.get("format") != config.SKELETON_FORMAT:
        raise ValueError(f"the skeleton for {video_id!r} has format {data.get('format')!r}, not {config.SKELETON_FORMAT}")
    if data.get("role") not in (TRAINING, GOLD):
        raise ValueError(f"the skeleton for {video_id!r} does not say role \"training\" or \"gold\"")
    return data


def video_list_reasons() -> dict[str, set[str]]:
    """Each video on RunItBack's list of videos not to label, and the reasons it is there.

    Raises ValueError if the list is missing or is not the list this code
    knows: a check that cannot read its list must stop the draft, not pass it.
    """
    path = config.VIDEO_LIST_FILE
    refused = "so no training video is drafted until it can be read (update the RunItBack folder)"
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(f"RunItBack's list of videos not to label is missing at {path}, {refused}") from None
    except (OSError, ValueError) as error:
        raise ValueError(f"RunItBack's list of videos not to label at {path} cannot be read ({error}), {refused}") from None
    if not isinstance(data, dict) or data.get("list_format") != config.VIDEO_LIST_FORMAT:
        found = data.get("list_format") if isinstance(data, dict) else None
        raise ValueError(
            f"RunItBack's list of videos not to label at {path} has list_format {found!r}, "
            f"not {config.VIDEO_LIST_FORMAT}, {refused}"
        )
    videos = data.get("videos")
    if not isinstance(videos, list):
        raise ValueError(f"RunItBack's list of videos not to label at {path} has no list of videos, {refused}")
    listed: dict[str, set[str]] = {}
    for entry in videos:
        reasons = entry.get("reasons") if isinstance(entry, dict) else None
        if not (isinstance(reasons, list) and reasons and isinstance(entry.get("video_id"), str)
                and all(isinstance(reason, str) for reason in reasons)):
            raise ValueError(f"RunItBack's list of videos not to label at {path} has an entry this code cannot read, {refused}")
        listed.setdefault(entry["video_id"], set()).update(reasons)
    return listed


def video_list_warning() -> str | None:
    """A warning if the video list in the RunItBack folder may be out of date, else None.

    Compares the list in the folder with the one on the folder's own record of
    GitHub's main (config.RUNITBACK_MAIN_REF). Nothing is fetched, so this is
    only as fresh as the folder's last fetch, and it changes nothing there.
    """
    path, ref = config.VIDEO_LIST_FILE, config.RUNITBACK_MAIN_REF

    def cannot(why: str) -> str:
        return f"could not check that RunItBack's list of videos not to label is up to date: {why}"

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(path.parent), *args], capture_output=True, timeout=10,
                              stdin=subprocess.DEVNULL)

    try:
        top = git("rev-parse", "--show-toplevel")
        if top.returncode != 0:
            return cannot(f"{path.parent} is not in a git checkout")
        in_repo = path.resolve().relative_to(Path(top.stdout.decode().strip()).resolve()).as_posix()
        on_main = git("show", f"{ref}:{in_repo}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return cannot(str(error))
    if on_main.returncode != 0:
        return cannot(f"the RunItBack folder has no {ref}, or {ref} has no list")
    try:
        same = json.loads(on_main.stdout) == json.loads(path.read_text())
    except (OSError, ValueError):
        same = False
    if same:
        return None
    return (f"RunItBack's list of videos not to label differs between the RunItBack folder and its {ref} "
            "(as of that folder's last fetch); if the folder is behind, update it before drafting, "
            "or a benchmark video may be missed")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _bounds(game: dict, video_id: str, where: str) -> tuple[float, float]:
    start, end = game.get("start_sec"), game.get("end_sec")
    if not (_number(start) and _number(end) and start < end):
        raise ValueError(f"game {game.get('game_number')!r} of {video_id!r} in {where} has no usable start and end")
    return float(start), float(end)


def resolve_game(video_id: str, game_number: int) -> dict:
    """Where a game's bounds come from: the hand-label file if it has the game, else the skeleton.

    Returns {"source": "labels" | "skeleton", "role", "file", "game", "start_sec",
    "end_sec", "notes", "list_warnings"}. The rules, agreed with RunItBack:
    - a training video that RunItBack's video list marks as a benchmark video
      or a gold video, or gives a reason this code does not know, is refused,
      and so is any training video while that list cannot be read;
    - a video whose skeleton and label file give different roles is refused;
    - the hand-label file's bounds win for every game it has;
    - a gold video's game is never taken from a skeleton: it has to be in the
      hand-label file, labelled, before anything drafts it;
    - a skeleton game is cut back where its edge runs into a game the label
      file has, so a draft never covers time that belongs to a hand-labelled
      game. If the two files disagree by more than an edge, it is refused.

    For a video with no label file, the skeleton's role is the only word on
    whether the video is gold. That role is typed by the person who made the
    skeleton, and nothing here can check it.
    """
    try:
        labels, role = load(video_id)
    except NoLabelFile:
        labels, role = None, None
    skeleton = load_skeleton(video_id)
    if labels is None and skeleton is None:
        raise NoLabelFile(f"no game list for {video_id!r}")
    if labels is not None and skeleton is not None and skeleton["role"] != role:
        raise ValueError(
            f"{video_id!r} has {role} hand labels but its skeleton says role {skeleton['role']!r}; "
            "a video must be one or the other, so nothing is drafted until they match"
        )
    role = role or skeleton["role"]
    # A gold video is not checked against the list: a benchmark video may be
    # gold, and the gold rules already keep it out of training.
    list_warnings = []
    if role == TRAINING:
        reasons = video_list_reasons().get(video_id, set())  # the whole id, compared exactly
        if BENCHMARK in reasons:
            # Training on such a video would inflate RunItBack's benchmarks, and its import refuses one.
            raise ValueError(
                f"{video_id!r} is a benchmark video: RunItBack's detection is measured on it, "
                "so it is never drafted as a training video"
            )
        if GOLD in reasons:
            # The list calls a video gold when it has a gold label file. Here it has
            # none, so its role came from a training file or from a skeleton.
            raise ValueError(
                f"RunItBack's list of videos not to label says {video_id!r} is gold, but its label files here "
                "make it a training video; a video must be one or the other, so nothing is drafted until they agree"
            )
        unknown = sorted(reasons - KNOWN_REASONS)
        if unknown:
            raise ValueError(
                f"RunItBack's list of videos not to label gives {video_id!r} a reason this code does not know "
                f"({', '.join(repr(reason) for reason in unknown)}), so it is not drafted as a training video "
                "until this code is told what that reason means"
            )
        warning = video_list_warning()
        list_warnings = [warning] if warning else []

    hand_games = labels.get("games", []) if labels else []
    for game in hand_games:
        if game.get("game_number") == game_number:
            start, end = _bounds(game, video_id, "the label file")
            return {"source": "labels", "role": role, "file": labels, "game": game,
                    "start_sec": start, "end_sec": end, "notes": [], "list_warnings": list_warnings}
    if skeleton is None:
        raise ValueError(f"video {video_id!r} has no game {game_number!r}")
    game = find_game(skeleton, video_id, game_number)
    if role == GOLD:
        raise ValueError(
            f"game {game_number} of gold video {video_id!r} is only in its skeleton; "
            "a gold game is labelled by hand before any draft of it is made"
        )
    # A skeleton game holds proposed bounds and nothing else. One that has been
    # labelled or renamed in place is not something to draft over.
    if game.get("status") != "skeleton" or game.get("labels"):
        raise ValueError(
            f"the skeleton's game {game_number} of {video_id!r} is not an empty skeleton game "
            f"(status {game.get('status')!r}, {len(game.get('labels') or [])} labels)"
        )
    start, end = _bounds(game, video_id, "the skeleton")
    notes = []
    for other in hand_games:
        other_start, other_end = _bounds(other, video_id, "the label file")
        if other_end <= start or other_start >= end:
            continue
        disagree = ValueError(
            f"the skeleton's game {game_number} of {video_id!r} ({game['start_sec']}-{game['end_sec']} s) and game "
            f"{other.get('game_number')} of the hand-label file ({other_start}-{other_end} s) cover the same time, "
            "so the two files disagree about the games"
        )
        if other_start <= start and other_end < end:  # the hand game covers this game's start
            notes.append(f"start moved from {start} s to {other_end} s, the end of hand-labelled game {other.get('game_number')}")
            start = other_end
        elif other_start > start and other_end >= end:  # the hand game covers this game's end
            notes.append(f"end moved from {end} s to {other_start} s, the start of hand-labelled game {other.get('game_number')}")
            end = other_start
        else:  # one lies inside the other
            raise disagree
        if start >= end:
            raise disagree
    return {"source": "skeleton", "role": role, "file": skeleton, "game": game,
            "start_sec": start, "end_sec": end, "notes": notes, "list_warnings": list_warnings}


def find_game(data: dict, video_id: str, game_number: int) -> dict:
    for game in data.get("games", []):
        if game.get("game_number") == game_number:
            return game
    raise ValueError(f"video {video_id!r} has no game {game_number!r}")
