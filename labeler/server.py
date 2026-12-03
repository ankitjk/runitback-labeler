"""The MCP server: the only code that touches the video, the model and label files.

Run it with:  uv run python -m labeler.server
It talks over stdin/stdout, so nothing here may print to stdout.
"""

import json
import os
import tempfile
from pathlib import Path

import cv2
from mcp.server.fastmcp import FastMCP, Image

from labeler import config, label_files
from labeler.guardrails import (
    check_llm_names, check_video_id, draft_path, model_file_sha256, unlabelled_seconds, validate_segments,
)
from labeler.inference import SceneModel

mcp = FastMCP("runitback-labeler", log_level="WARNING")

BATCH_SIZE = 32
_model: SceneModel | None = None


def _get_model() -> SceneModel:
    global _model
    if _model is None:
        _model = SceneModel(config.MODEL_DIR)
    return _model


def _scene_model_record() -> dict:
    """Which scene model this server uses: its folder's name and the hash of its file.

    The server writes this itself, so a caller cannot claim a different model.
    """
    return {"scene_model": config.MODEL_DIR.name, "scene_model_sha256": model_file_sha256(config.MODEL_DIR)}


def _video_path(video_id: str) -> Path:
    check_video_id(video_id)
    path = config.VIDEO_CACHE_DIR / f"{video_id}.mp4"
    if not path.is_file():
        raise ValueError(f"no video for {video_id!r} in the video cache")
    return path


# Fields of a game that a draft sets itself and so never copies, from a skeleton or a hand-label file.
_DRAFT_OWN_GAME_FIELDS = {"game_number", "stage", "start_sec", "end_sec", "labels", "status", "produced_by",
                          "bounds_confirmed"}
_DRAFT_OWN_FILE_FIELDS = {"video_id", "video_path", "games"}


def _game_field_ids() -> list[str]:
    """The ids of the fields that describe a game (RunItBack: stage and both characters), from the copied schema."""
    fields = json.loads(config.SCHEMA_FILE.read_text())["group_fields"]
    return [field["id"] for field in fields]


def game_bounds(video_id: str, game_number: int) -> dict:
    """A game's start, end, stage and characters, and the video's role. Never returns the game's labels.

    The bounds come from the hand-label file if it has the game, and otherwise
    from the video's label skeleton (label_files.resolve_game has the rules).
    A training video that RunItBack's video list calls a benchmark or gold
    video, or gives a reason this code does not know, is refused there.

    A gold game is labelled by hand before any draft of it exists, so that the
    person labelling it is not steered by a draft. This refuses a gold game
    whose hand labels do not yet cover it from start to end, which stops every
    tool that would draft it. A game saved part-way through is still refused.
    """
    found = label_files.resolve_game(video_id, game_number)
    game, start, end, role = found["game"], found["start_sec"], found["end_sec"], found["role"]
    if role == label_files.GOLD:
        missing = unlabelled_seconds(game.get("labels"), start, end)
        if missing > config.GOLD_MAX_UNLABELLED_SEC:
            raise ValueError(
                f"game {game_number} of gold video {video_id!r} is not fully hand-labelled yet "
                f"({missing:.1f} s of its {end - start:.1f} s has no label); "
                "a gold game is labelled by hand before any draft of it is made"
            )
    bounds = {
        "video_path": found["file"].get("video_path", f".video_cache/{video_id}.mp4"),
        "stage": game.get("stage", "unknown"),
        "start_sec": start,
        "end_sec": end,
        "role": role,
        "bounds_source": found["source"],
        "warnings": list(found["list_warnings"]),
    }
    if found["source"] == "labels":
        # What the hand-label file says about the game itself (stage, characters)
        # goes into the draft, so a person does not set it twice. Nothing about
        # its labels does: not the labels, and not who made them or how
        # (labelled_by, mode), because the draft's labels are not theirs.
        bounds["game_fields"] = {field: game[field] for field in _game_field_ids()
                                 if field in game and field not in _DRAFT_OWN_GAME_FIELDS}
    if found["source"] == "skeleton":
        detection = found["file"].get("detection")
        detected = detection.get("warnings", []) if isinstance(detection, dict) else []
        bounds["warnings"] += [str(w) for w in detected] + [f"game {game_number}: {note}" for note in found["notes"]]
        # Carried into the draft unchanged, so the labelling tool still has them.
        bounds["skeleton_game"] = {k: v for k, v in game.items() if k not in _DRAFT_OWN_GAME_FIELDS}
        bounds["skeleton_file"] = {k: v for k, v in found["file"].items() if k not in _DRAFT_OWN_FILE_FIELDS}
        # Bounds count as confirmed only if the skeleton says exactly true, and
        # never once this code has moved an edge: nobody confirmed the new edge.
        bounds["skeleton_game"]["bounds_confirmed"] = game.get("bounds_confirmed") is True and not found["notes"]
        if found["notes"]:
            bounds["skeleton_game"]["bounds_cut_to_hand_labels"] = True
    return bounds


def _bounds_record(bounds: dict) -> dict:
    """What a caller is told about where a game's bounds came from."""
    return {"role": bounds["role"], "bounds_source": bounds["bounds_source"], "warnings": bounds["warnings"]}


def _sample_times(start: float, end: float, fps: float) -> list[float]:
    """The middle of each 1/fps-second cell between start and end."""
    step = 1.0 / fps
    times = []
    t = start + step / 2
    while t < end:
        times.append(t)
        t += step
    return times


def _read_frames(video: Path, times: list[float]):
    """Yield (time, frame) reading forward through the video, which is faster than seeking each time."""
    cap = cv2.VideoCapture(str(video))
    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        targets = [round(t * video_fps) for t in times]
        cap.set(cv2.CAP_PROP_POS_FRAMES, targets[0])
        position = targets[0]
        for t, target in zip(times, targets):
            while position < target:
                if not cap.grab():
                    return
                position += 1
            ok, frame = cap.read()
            position += 1
            if not ok:
                return
            yield t, frame
    finally:
        cap.release()


def _merge(times: list[float], predictions: list[tuple[str, float]], start: float, end: float, fps: float) -> list[dict]:
    """Join neighbouring frames with the same class into segments."""
    step = 1.0 / fps
    segments = []
    for i, ((cls, confidence), _t) in enumerate(zip(predictions, times)):
        cell_start = start + i * step
        cell_end = min(start + (i + 1) * step, end)
        if segments and segments[-1]["class"] == cls:
            segments[-1]["end_sec"] = cell_end
            segments[-1]["_confidences"].append(confidence)
        else:
            segments.append({"class": cls, "start_sec": cell_start, "end_sec": cell_end, "_confidences": [confidence]})
    if segments:
        segments[-1]["end_sec"] = end
    for segment in segments:
        confidences = segment.pop("_confidences")
        segment["start_sec"] = round(segment["start_sec"], 2)
        segment["end_sec"] = round(segment["end_sec"], 2)
        segment["mean_confidence"] = round(sum(confidences) / len(confidences), 4)
        segment["min_confidence"] = round(min(confidences), 4)
        segment["n_frames"] = len(confidences)
    return segments


def _write_json(path: Path, data: dict) -> None:
    """Write to a temporary file, then rename, so a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


@mcp.tool()
def predict_segments(video_id: str, game_number: int, sample_fps: int | None = None) -> dict:
    """Label one game with the small scene model and return its segments.

    Samples the game a few times per second (sample_fps, 1-10; the project
    default if omitted), classifies each frame, and merges neighbouring frames
    with the same class. Each segment has class, start_sec, end_sec,
    mean_confidence, min_confidence and n_frames. The result also names the
    scene model used (scene_model, scene_model_sha256), the video's role
    (training or gold), where the game's bounds came from (bounds_source:
    "labels" for the hand-label file, "skeleton" for detected bounds nobody has
    confirmed) and any warnings about those bounds. A gold game that is not
    fully hand-labelled yet is refused.
    """
    video = _video_path(video_id)
    bounds = game_bounds(video_id, game_number)
    fps = config.SAMPLE_FPS if sample_fps is None else sample_fps
    if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= 10:
        raise ValueError(f"sample_fps {fps!r} must be a whole number from 1 to 10")
    model = _get_model()

    cache_file = config.OUTPUT_DIR / "cache" / f"predictions_{video_id}_g{game_number}_{fps}fps_{model.fingerprint}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text())
        # A cached result is reused only if the game's bounds have not been changed since.
        if (cached.get("start_sec"), cached.get("end_sec")) == (bounds["start_sec"], bounds["end_sec"]):
            return {**cached, **_bounds_record(bounds), **_scene_model_record()}

    times = _sample_times(bounds["start_sec"], bounds["end_sec"], fps)
    predictions, batch = [], []
    for _t, frame in _read_frames(video, times):
        batch.append(frame)
        if len(batch) == BATCH_SIZE:
            predictions.extend(model.predict(batch))
            batch = []
    if batch:
        predictions.extend(model.predict(batch))
    if len(predictions) != len(times):
        raise RuntimeError(f"read {len(predictions)} of {len(times)} frames from the video")

    result = {
        "video_id": video_id,
        "game_number": game_number,
        "stage": bounds["stage"],
        "start_sec": bounds["start_sec"],
        "end_sec": bounds["end_sec"],
        "sample_fps": fps,
        "n_frames": len(times),
        "segments": _merge(times, predictions, bounds["start_sec"], bounds["end_sec"], fps),
    }
    _write_json(cache_file, result)
    return {**result, **_bounds_record(bounds), **_scene_model_record()}


@mcp.tool()
def get_frame(video_id: str, t_sec: float, max_width: int = 1280) -> Image:
    """Return the video frame at t_sec (seconds from the start of the video) as a JPEG."""
    video = _video_path(video_id)
    if not 64 <= max_width <= 1920:
        raise ValueError("max_width must be between 64 and 1920")
    cap = cv2.VideoCapture(str(video))
    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / video_fps
        if not 0 <= t_sec < duration:
            raise ValueError(f"t_sec {t_sec} is outside the video (0-{duration:.1f} s)")
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t_sec * video_fps))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"could not read the frame at {t_sec} s")
    height, width = frame.shape[:2]
    if width > max_width:
        frame = cv2.resize(frame, (max_width, round(height * max_width / width)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("could not encode the frame")
    return Image(data=jpeg.tobytes(), format="jpeg")


@mcp.tool()
def save_draft_labels(
    video_id: str, game_number: int, segments: list[dict], llm_model: str = "", llm_prompt_id: str = ""
) -> dict:
    """Check a game's draft labels and, only if every check passes, write them under output/.

    Each segment needs start_sec, end_sec, class (one of the 14 scene classes)
    and source (model, llm or human). llm_model and llm_prompt_id name the LLM
    and prompt that gave the second opinions, if one was used; they are recorded
    in the draft beside the scene model. A gold video's draft is marked
    "role": "gold": it is for measuring, never for training. Returns {"saved": true, "path": ...} or
    {"saved": false, "errors": [...]} listing every broken rule.
    """
    _video_path(video_id)
    path = draft_path(config.OUTPUT_DIR, video_id, game_number)
    bounds = game_bounds(video_id, game_number)

    existing_segments = []
    if path.is_file():
        for game in json.loads(path.read_text()).get("games", []):
            if game.get("game_number") == game_number:
                existing_segments = game.get("labels", [])

    errors = validate_segments(
        segments, bounds["start_sec"], bounds["end_sec"], config.BOUNDS_TOLERANCE_SEC, existing_segments
    )
    errors += check_llm_names(llm_model, llm_prompt_id)
    produced_by = {**_scene_model_record(), "llm_model": llm_model or None, "llm_prompt_id": llm_prompt_id or None}
    if produced_by["scene_model_sha256"] is None:
        errors.append(f"no scene model file in {config.MODEL_DIR.name}, so the draft could not say what made it")
    if errors:
        return {"saved": False, "errors": errors, "warnings": bounds["warnings"]}

    from_skeleton = bounds["bounds_source"] == "skeleton"
    draft = {
        # A draft made from a skeleton keeps the skeleton's own fields (role,
        # fps, detection and its warnings, and any this code does not know).
        **(bounds["skeleton_file"] if from_skeleton else {}),
        "video_id": video_id,
        "video_path": bounds["video_path"],
        # A gold video's draft is for measuring only. Marked gold, RunItBack's
        # training refuses it even if the file is copied into its label folder.
        **({"role": label_files.GOLD} if bounds["role"] == label_files.GOLD else {}),
        "games": [
            {
                # go_sec and the rest come over as the skeleton had them. Only
                # RunItBack's labelling tool confirms bounds or calls a game
                # labelled; here it is a draft.
                **(bounds["skeleton_game"] if from_skeleton else bounds["game_fields"]),
                **({"status": "draft"} if from_skeleton else {}),
                "game_number": game_number,
                "stage": bounds["stage"],
                "start_sec": bounds["start_sec"],
                "end_sec": bounds["end_sec"],
                "produced_by": produced_by,  # what made this draft
                "labels": segments,
            }
        ],
    }
    _write_json(path, draft)
    return {"saved": True, "path": str(path), "n_segments": len(segments),
            "bounds_source": bounds["bounds_source"], "warnings": bounds["warnings"]}


if __name__ == "__main__":
    mcp.run()
