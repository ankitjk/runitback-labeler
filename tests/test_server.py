"""The server's tools, run against a tiny made-up video and game list in a temporary folder."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from labeler import config, server

VIDEO_ID = "TESTvideo01"


@pytest.fixture
def world(tmp_path, monkeypatch):
    videos, truth, gold, output = tmp_path / "videos", tmp_path / "truth", tmp_path / "gold", tmp_path / "output"
    for folder in (videos, truth, gold):
        folder.mkdir()
    monkeypatch.setattr(config, "VIDEO_CACHE_DIR", videos)
    monkeypatch.setattr(config, "GROUND_TRUTH_DIR", truth)
    monkeypatch.setattr(config, "GOLD_LABELS_DIR", gold)
    monkeypatch.setattr(config, "OUTPUT_DIR", output)
    model_dir = tmp_path / "test_model"
    model_dir.mkdir()
    (model_dir / "scene_classifier.onnx").write_bytes(b"stands in for a model file")
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)

    writer = cv2.VideoWriter(str(videos / f"{VIDEO_ID}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 180))
    for i in range(50):  # 5 seconds
        writer.write(np.full((180, 320, 3), i * 5, dtype=np.uint8))
    writer.release()

    (truth / f"{VIDEO_ID}.json").write_text(json.dumps({
        "video_id": VIDEO_ID,
        "video_path": f".video_cache/{VIDEO_ID}.mp4",
        "games": [{"game_number": 1, "stage": "battlefield", "start_sec": 1.0, "end_sec": 4.0,
                   "labels": [{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}]}],
    }))
    return output


def seg(start, end, cls="both_grounded", source="model", **extra):
    return {"start_sec": start, "end_sec": end, "class": cls, "source": source, **extra}


def test_game_bounds_never_returns_labels(world):
    bounds = server.game_bounds(VIDEO_ID, 1)
    assert bounds == {"video_path": f".video_cache/{VIDEO_ID}.mp4", "stage": "battlefield",
                      "start_sec": 1.0, "end_sec": 4.0, "role": "training"}


def test_unknown_game_and_unknown_video_are_refused(world):
    with pytest.raises(ValueError, match="has no game"):
        server.game_bounds(VIDEO_ID, 2)
    with pytest.raises(ValueError, match="no video"):
        server.get_frame("NOSUCHvideo", 1.0)
    with pytest.raises(ValueError, match="no video"):
        server.save_draft_labels("NOSUCHvideo", 1, [seg(1, 2)])
    with pytest.raises(ValueError, match="not a valid id"):
        server.predict_segments("../../secret", 1)


def test_get_frame_returns_a_jpeg_and_respects_max_width(world):
    image = server.get_frame(VIDEO_ID, 2.0, max_width=160)
    assert image.data[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(image.data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (90, 160)


@pytest.mark.parametrize("t", [-1.0, 5.0, 999.0])
def test_get_frame_refuses_times_outside_the_video(world, t):
    with pytest.raises(ValueError, match="outside the video"):
        server.get_frame(VIDEO_ID, t)


def test_good_save_writes_the_label_format(world):
    result = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 2.5), seg(2.5, 4.0, "one_airborne", "llm")])
    assert result["saved"] is True
    draft = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())
    assert draft["video_id"] == VIDEO_ID
    game = draft["games"][0]
    assert (game["game_number"], game["stage"], game["start_sec"], game["end_sec"]) == (1, "battlefield", 1.0, 4.0)
    assert [label["class"] for label in game["labels"]] == ["both_grounded", "one_airborne"]


def test_refused_save_writes_nothing(world):
    result = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 2.0, "flying_kick")])
    assert result["saved"] is False and result["errors"]
    assert not world.exists() or list(world.iterdir()) == []


def test_refused_save_leaves_the_earlier_draft_alone(world):
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    before = (world / f"{VIDEO_ID}_g1_draft.json").read_text()
    assert server.save_draft_labels(VIDEO_ID, 1, [seg(0.0, 9.0)])["saved"] is False
    assert (world / f"{VIDEO_ID}_g1_draft.json").read_text() == before
    assert [p.name for p in world.iterdir()] == [f"{VIDEO_ID}_g1_draft.json"]


def test_a_later_save_cannot_change_a_human_segment(world):
    human = seg(1.0, 2.0, "one_offstage", "human")
    assert server.save_draft_labels(VIDEO_ID, 1, [human, seg(2.0, 4.0)])["saved"] is True
    changed = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 2.0, "both_offstage", "model"), seg(2.0, 4.0)])
    assert changed["saved"] is False and "human-labelled segment" in changed["errors"][0]
    kept = server.save_draft_labels(VIDEO_ID, 1, [human, seg(2.0, 4.0, "one_airborne", "llm")])
    assert kept["saved"] is True


def test_merge_joins_neighbouring_frames():
    times = server._sample_times(10.0, 12.0, 2)
    assert times == [10.25, 10.75, 11.25, 11.75]
    predictions = [("both_grounded", 0.9), ("both_grounded", 0.5), ("one_airborne", 0.6), ("both_grounded", 0.7)]
    segments = server._merge(times, predictions, 10.0, 12.0, 2)
    assert [(s["class"], s["start_sec"], s["end_sec"], s["n_frames"]) for s in segments] == [
        ("both_grounded", 10.0, 11.0, 2), ("one_airborne", 11.0, 11.5, 1), ("both_grounded", 11.5, 12.0, 1)]
    assert segments[0]["mean_confidence"] == 0.7 and segments[0]["min_confidence"] == 0.5


@pytest.mark.parametrize("bad", [0, 11, 2.5, "4", True])
def test_predict_refuses_a_bad_sample_rate(world, bad):
    with pytest.raises(ValueError, match="sample_fps"):
        server.predict_segments(VIDEO_ID, 1, sample_fps=bad)


def test_a_draft_records_what_produced_it(world, tmp_path, monkeypatch):
    model_dir = tmp_path / "run_42"
    model_dir.mkdir()
    (model_dir / "scene_classifier.onnx").write_bytes(b"not a real model")
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)], llm_model="some-llm", llm_prompt_id="v1_abcd1234")
    produced_by = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())["games"][0]["produced_by"]
    assert produced_by["scene_model"] == "run_42"
    assert produced_by["scene_model_sha256"] == hashlib.sha256(b"not a real model").hexdigest()
    assert (produced_by["llm_model"], produced_by["llm_prompt_id"]) == ("some-llm", "v1_abcd1234")


def test_a_draft_made_without_an_llm_says_so(world):
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    produced_by = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())["games"][0]["produced_by"]
    assert produced_by["llm_model"] is None and produced_by["llm_prompt_id"] is None


def test_an_llm_name_that_is_not_an_id_is_refused(world):
    result = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)], llm_model="../../x")
    assert result["saved"] is False and "llm_model" in result["errors"][0]
    assert not (world / f"{VIDEO_ID}_g1_draft.json").exists()


def test_a_save_is_refused_when_there_is_no_model_file_to_name(world, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "nothing_here")
    result = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    assert result["saved"] is False and "no scene model file" in result["errors"][0]


def make_gold(world, labels):
    """Turn the test video into a gold video: its label file moves to the gold folder and says so."""
    truth_file = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    data = json.loads(truth_file.read_text())
    truth_file.unlink()
    data["role"] = "gold"
    data["games"][0]["labels"] = labels
    (config.GOLD_LABELS_DIR / f"{VIDEO_ID}.json").write_text(json.dumps(data))


def test_a_gold_game_with_no_hand_labels_cannot_be_drafted(world):
    # Gold games are labelled by hand first, so the person is never steered by a draft.
    make_gold(world, labels=[])
    for tool in (lambda: server.predict_segments(VIDEO_ID, 1), lambda: server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])):
        with pytest.raises(ValueError, match="not fully hand-labelled"):
            tool()
    assert not world.exists() or list(world.iterdir()) == []


def test_a_gold_game_saved_part_way_through_cannot_be_drafted(world, monkeypatch):
    # One label is not a labelled game: the rest would no longer be labelled blind.
    monkeypatch.setattr(config, "GOLD_MAX_UNLABELLED_SEC", 0.5)
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 2.0, "class": "both_grounded"}])
    with pytest.raises(ValueError, match="2.0 s of its 3.0 s has no label"):
        server.game_bounds(VIDEO_ID, 1)
    # Small gaps between segments, as real hand labels have, are allowed.
    make_gold_labels = [{"start_sec": 1.0, "end_sec": 2.4, "class": "both_grounded"},
                        {"start_sec": 2.5, "end_sec": 4.0, "class": "one_airborne"}]
    gold_file = config.GOLD_LABELS_DIR / f"{VIDEO_ID}.json"
    data = json.loads(gold_file.read_text())
    data["games"][0]["labels"] = make_gold_labels
    gold_file.write_text(json.dumps(data))
    assert server.game_bounds(VIDEO_ID, 1)["role"] == "gold"


def test_a_label_file_must_name_the_video_it_was_opened_for(world):
    # On a file system that ignores letter case, "testVIDEO01" opens TESTvideo01.json.
    truth_file = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    truth_file.rename(config.GROUND_TRUTH_DIR / "testVIDEO01.json")
    with pytest.raises(ValueError, match="not a label file for"):
        server.game_bounds("testVIDEO01", 1)
    (config.GROUND_TRUTH_DIR / "testVIDEO01.json").write_text("[1, 2]")
    with pytest.raises(ValueError, match="not a label file for"):
        server.game_bounds("testVIDEO01", 1)


def test_a_cached_prediction_is_not_reused_after_the_games_bounds_change(world, monkeypatch):
    class FakeModel:
        fingerprint = "fake"

        def predict(self, frames):
            return [("both_grounded", 0.9)] * len(frames)

    monkeypatch.setattr(server, "_get_model", lambda: FakeModel())
    assert server.predict_segments(VIDEO_ID, 1)["end_sec"] == 4.0
    truth_file = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    data = json.loads(truth_file.read_text())
    data["games"][0]["end_sec"] = 3.0
    truth_file.write_text(json.dumps(data))
    result = server.predict_segments(VIDEO_ID, 1)
    assert result["end_sec"] == 3.0 and result["segments"][-1]["end_sec"] == 3.0


def test_a_gold_games_draft_is_marked_gold_so_training_refuses_it(world):
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    assert server.game_bounds(VIDEO_ID, 1)["role"] == "gold"
    assert server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])["saved"] is True
    assert json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())["role"] == "gold"


def test_a_training_videos_draft_has_no_role(world):
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    assert "role" not in json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())


def test_a_video_whose_role_is_unclear_is_refused(world):
    truth_file = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    gold_file = config.GOLD_LABELS_DIR / f"{VIDEO_ID}.json"
    data = json.loads(truth_file.read_text())

    gold_file.write_text(json.dumps({**data, "role": "gold"}))  # labels in both folders
    with pytest.raises(ValueError, match="both training and gold"):
        server.game_bounds(VIDEO_ID, 1)

    truth_file.unlink()
    gold_file.write_text(json.dumps(data))  # in the gold folder, but not marked gold
    with pytest.raises(ValueError, match="does not say role"):
        server.game_bounds(VIDEO_ID, 1)

    gold_file.unlink()
    truth_file.write_text(json.dumps({**data, "role": "gold"}))  # marked gold, but in the training folder
    with pytest.raises(ValueError, match="in the training folder"):
        server.game_bounds(VIDEO_ID, 1)
