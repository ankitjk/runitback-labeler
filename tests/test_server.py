"""The server's tools, run against a tiny made-up video and game list in a temporary folder."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from conftest import write_video_list
from labeler import config, label_files, server

VIDEO_ID = "TESTvideo01"


@pytest.fixture
def world(tmp_path, monkeypatch):
    videos, truth, gold, output = tmp_path / "videos", tmp_path / "truth", tmp_path / "gold", tmp_path / "output"
    skeletons = tmp_path / "skeletons"
    for folder in (videos, truth, gold, skeletons):
        folder.mkdir()
    monkeypatch.setattr(config, "SKELETONS_DIR", skeletons)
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
                      "start_sec": 1.0, "end_sec": 4.0, "role": "training",
                      "bounds_source": "labels", "warnings": [], "game_fields": {}}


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


def make_skeleton(role="training", games=None, **extra):
    """Write a label skeleton for the test video, shaped like RunItBack's tools/make_label_skeleton.py output."""
    games = games or [(1, 0.5, 4.2), (2, 4.2, 5.0)]
    data = {
        "video_id": VIDEO_ID, "video_path": f".video_cache/{VIDEO_ID}.mp4", "format": 1, "role": role,
        "fps": 10.0, "duration_sec": 5.0, "resolution": [320, 180],
        "detection": {"method": "go-game-hud-1", "sample_interval_sec": 0.5, "counts": {"games": len(games)},
                      "warnings": ["Ignored a GO! at 3.0s"]},
        "games": [{"game_number": n, "stage": "unknown", "start_sec": start, "end_sec": end, "labels": [],
                   "status": "skeleton", "bounds_confirmed": False, "ends_with_game_screen": True,
                   "go_sec": start + 0.1, "game_sec": None, "start_source": "go", "end_source": "hud",
                   "a_field_added_later": "kept"} for n, start, end in games],
        **extra,
    }
    (config.SKELETONS_DIR / f"{VIDEO_ID}.json").write_text(json.dumps(data))


def test_the_hand_label_files_bounds_win_over_the_skeletons(world):
    make_skeleton()  # the skeleton says game 1 is 0.5-4.2 s; the hand-label file says 1.0-4.0 s
    bounds = server.game_bounds(VIDEO_ID, 1)
    assert (bounds["start_sec"], bounds["end_sec"], bounds["bounds_source"]) == (1.0, 4.0, "labels")
    assert bounds["stage"] == "battlefield" and bounds["warnings"] == []
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    draft = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())
    assert "status" not in draft["games"][0] and "detection" not in draft


def test_a_game_only_the_skeleton_has_gets_its_bounds_from_the_skeleton(world):
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()  # a video nobody has labelled
    make_skeleton()
    bounds = server.game_bounds(VIDEO_ID, 1)
    assert (bounds["start_sec"], bounds["end_sec"], bounds["bounds_source"]) == (0.5, 4.2, "skeleton")
    assert bounds["role"] == "training" and bounds["warnings"] == ["Ignored a GO! at 3.0s"]
    assert "labels" not in bounds and "labels" not in bounds["skeleton_game"]


def test_a_draft_from_a_skeleton_is_a_draft_with_unconfirmed_bounds_and_keeps_the_skeletons_fields(world):
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()
    make_skeleton(a_file_field_added_later=[1, 2])
    result = server.save_draft_labels(VIDEO_ID, 1, [seg(0.5, 4.2)])
    assert result["saved"] is True and result["bounds_source"] == "skeleton"
    assert result["warnings"] == ["Ignored a GO! at 3.0s"]  # shown to the person, never a reason to refuse
    draft = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())
    game = draft["games"][0]
    assert game["status"] == "draft" and game["bounds_confirmed"] is False
    assert (game["start_sec"], game["end_sec"], game["stage"]) == (0.5, 4.2, "unknown")
    assert (game["ends_with_game_screen"], game["go_sec"], game["game_sec"]) == (True, 0.6, None)
    assert (game["start_source"], game["end_source"], game["a_field_added_later"]) == ("go", "hud", "kept")
    assert game["produced_by"]["scene_model"] == "test_model" and len(game["labels"]) == 1
    assert (draft["format"], draft["role"], draft["fps"], draft["duration_sec"]) == (1, "training", 10.0, 5.0)
    assert draft["resolution"] == [320, 180] and draft["a_file_field_added_later"] == [1, 2]
    assert draft["detection"]["warnings"] == ["Ignored a GO! at 3.0s"]
    assert [g["game_number"] for g in draft["games"]] == [1]  # the other game's skeleton entry is not copied


def test_a_skeleton_game_is_cut_back_where_a_hand_labelled_game_already_is(world):
    make_skeleton(games=[(1, 0.5, 3.6), (2, 3.6, 5.0)])  # the hand-label file has game 1 as 1.0-4.0 s
    bounds = server.game_bounds(VIDEO_ID, 2)
    assert (bounds["start_sec"], bounds["end_sec"], bounds["bounds_source"]) == (4.0, 5.0, "skeleton")
    assert any("start moved from 3.6 s to 4.0 s" in w for w in bounds["warnings"])
    result = server.save_draft_labels(VIDEO_ID, 2, [seg(3.6, 5.0)])
    assert result["saved"] is False  # 3.6-4.0 s belongs to the hand-labelled game
    assert server.save_draft_labels(VIDEO_ID, 2, [seg(4.0, 5.0)])["saved"] is True
    game = json.loads((world / f"{VIDEO_ID}_g2_draft.json").read_text())["games"][0]
    assert game["bounds_cut_to_hand_labels"] is True and game["start_sec"] == 4.0

    make_skeleton(games=[(1, 0.5, 2.0), (2, 2.0, 3.5)])  # game 2 wholly inside the hand-labelled game 1
    with pytest.raises(ValueError, match="disagree about the games"):
        server.game_bounds(VIDEO_ID, 2)
    make_skeleton(games=[(1, 0.2, 0.5), (2, 0.5, 5.0)])  # the hand-labelled game 1 wholly inside game 2
    with pytest.raises(ValueError, match="disagree about the games"):
        server.game_bounds(VIDEO_ID, 2)


def edit_skeleton_game(**change):
    path = config.SKELETONS_DIR / f"{VIDEO_ID}.json"
    data = json.loads(path.read_text())
    for key, value in change.items():
        if value is None:
            data["games"][0].pop(key, None)
        else:
            data["games"][0][key] = value
    path.write_text(json.dumps(data))


def test_bounds_are_confirmed_only_if_the_skeleton_says_so_and_no_edge_was_moved(world):
    truth_file = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    hand = truth_file.read_text()
    truth_file.unlink()
    make_skeleton()
    edit_skeleton_game(bounds_confirmed=None)  # a skeleton that does not say
    assert server.game_bounds(VIDEO_ID, 1)["skeleton_game"]["bounds_confirmed"] is False
    edit_skeleton_game(bounds_confirmed=True)  # a person confirmed them in RunItBack's tool
    assert server.game_bounds(VIDEO_ID, 1)["skeleton_game"]["bounds_confirmed"] is True

    truth_file.write_text(hand)  # hand-labelled game 1 is 1.0-4.0 s
    make_skeleton(games=[(2, 3.6, 5.0)])
    edit_skeleton_game(bounds_confirmed=True)
    cut = server.game_bounds(VIDEO_ID, 2)  # its start is moved to 4.0 s, which nobody confirmed
    assert cut["start_sec"] == 4.0 and cut["skeleton_game"]["bounds_confirmed"] is False


@pytest.mark.parametrize("change", [{"status": "labelled"}, {"status": None},
                                    {"labels": [{"start_sec": 0.5, "end_sec": 1.0, "class": "pre_game"}]}])
def test_a_skeleton_game_that_is_no_longer_an_empty_skeleton_is_refused(world, change):
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()
    make_skeleton()
    edit_skeleton_game(**change)
    with pytest.raises(ValueError, match="not an empty skeleton game"):
        server.game_bounds(VIDEO_ID, 1)


def test_a_hand_labelled_game_without_usable_bounds_is_a_clear_refusal(world):
    truth_file = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    data = json.loads(truth_file.read_text())
    del data["games"][0]["end_sec"]
    truth_file.write_text(json.dumps(data))
    make_skeleton()
    for game_number in (1, 2):
        with pytest.raises(ValueError, match="in the label file has no usable start and end"):
            server.game_bounds(VIDEO_ID, game_number)


def test_a_skeleton_and_a_label_file_that_disagree_on_the_role_are_refused(world):
    make_skeleton(role="gold")  # the label file is in the training folder
    for tool in (lambda: server.predict_segments(VIDEO_ID, 1), lambda: server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)]),
                 lambda: server.game_bounds(VIDEO_ID, 2)):
        with pytest.raises(ValueError, match="skeleton says role 'gold'"):
            tool()
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    make_skeleton(role="training")
    with pytest.raises(ValueError, match="skeleton says role 'training'"):
        server.game_bounds(VIDEO_ID, 1)
    assert not world.exists() or list(world.iterdir()) == []


def test_a_gold_game_is_never_drafted_from_skeleton_bounds(world):
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    make_skeleton(role="gold")
    assert server.game_bounds(VIDEO_ID, 1)["bounds_source"] == "labels"  # labelled by hand: allowed, on its own bounds
    for tool in (lambda: server.predict_segments(VIDEO_ID, 2), lambda: server.save_draft_labels(VIDEO_ID, 2, [seg(4.2, 5.0)])):
        with pytest.raises(ValueError, match="only in its skeleton"):
            tool()
    (config.GOLD_LABELS_DIR / f"{VIDEO_ID}.json").unlink()  # a gold video with a skeleton and no hand labels at all
    with pytest.raises(ValueError, match="only in its skeleton"):
        server.game_bounds(VIDEO_ID, 1)


@pytest.mark.parametrize("change, message", [
    ({"format": 2}, "has format 2"),
    ({"role": "test"}, "does not say role"),
    ({"video_id": "SOMEotherID"}, "not a label file for"),
])
def test_a_skeleton_this_code_cannot_trust_is_refused(world, change, message):
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()
    make_skeleton(**change)
    with pytest.raises(ValueError, match=message):
        server.game_bounds(VIDEO_ID, 1)


def test_a_skeleton_game_without_a_usable_start_and_end_is_refused(world):
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()
    make_skeleton(games=[(1, 4.0, 4.0)])
    with pytest.raises(ValueError, match="no usable start and end"):
        server.game_bounds(VIDEO_ID, 1)
    with pytest.raises(ValueError, match="has no game 7"):
        server.game_bounds(VIDEO_ID, 7)


def test_predict_says_where_the_bounds_came_from(world, monkeypatch):
    class FakeModel:
        fingerprint = "fake"

        def predict(self, frames):
            return [("both_grounded", 0.9)] * len(frames)

    monkeypatch.setattr(server, "_get_model", lambda: FakeModel())
    make_skeleton(games=[(1, 0.5, 4.2), (2, 4.2, 4.9)])
    truth = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    data = json.loads(truth.read_text())
    data["games"][0].update(character_p1="shulk", character_p2="falco")
    truth.write_text(json.dumps(data))
    from_labels = server.predict_segments(VIDEO_ID, 1)
    assert from_labels["bounds_source"] == "labels"
    # The prediction tool hands back the stage and nothing else the hand-label file says about the game.
    assert "game_fields" not in from_labels and "shulk" not in json.dumps(from_labels)
    for _ in range(2):  # the second time from the cache
        result = server.predict_segments(VIDEO_ID, 2)
        assert (result["bounds_source"], result["start_sec"], result["end_sec"]) == ("skeleton", 4.2, 4.9)
        assert result["warnings"] == ["Ignored a GO! at 3.0s"] and result["role"] == "training"


# RunItBack's list of videos not to label. Every test starts with an empty list (tests/conftest.py).

def test_a_benchmark_video_is_never_drafted_as_a_training_video(world, video_list):
    write_video_list(video_list, [(VIDEO_ID, ["benchmark"])])
    for tool in (lambda: server.game_bounds(VIDEO_ID, 1), lambda: server.predict_segments(VIDEO_ID, 1),
                 lambda: server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])):
        with pytest.raises(ValueError, match="is a benchmark video"):
            tool()
    assert not world.exists() or list(world.iterdir()) == []


def test_a_benchmark_video_is_not_drafted_from_a_skeleton_either(world, video_list):
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()  # the skeleton is all there is
    make_skeleton()
    assert server.game_bounds(VIDEO_ID, 1)["bounds_source"] == "skeleton"
    write_video_list(video_list, [(VIDEO_ID, ["benchmark"])])
    with pytest.raises(ValueError, match="is a benchmark video"):
        server.game_bounds(VIDEO_ID, 1)


def test_a_benchmark_video_may_be_gold(world, video_list):
    write_video_list(video_list, [(VIDEO_ID, ["benchmark", "gold"])])
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    assert server.game_bounds(VIDEO_ID, 1)["role"] == "gold"


def test_the_benchmark_check_matches_the_whole_id_exactly(world, video_list):
    near = [VIDEO_ID[:-1], VIDEO_ID + "x", VIDEO_ID.lower(), " " + VIDEO_ID]
    write_video_list(video_list, [(video_id, ["benchmark"]) for video_id in near])
    assert server.game_bounds(VIDEO_ID, 1)["role"] == "training"


def test_a_labelled_video_is_still_drafted(world, video_list):
    # "labelled" is there to stop a community labeller repeating work; this
    # pipeline drafts labelled games on purpose, to be scored against them.
    write_video_list(video_list, [(VIDEO_ID, ["labelled"]), ("OTHERvideo1", ["benchmark", "holdout"])])
    assert server.game_bounds(VIDEO_ID, 1)["warnings"] == []


@pytest.mark.parametrize("reasons, named", [
    (["holdout"], "'holdout'"),
    (["labelled", "holdout"], "'holdout'"),
    (["zebra", "holdout"], "'holdout', 'zebra'"),
    (["Benchmark"], "'Benchmark'"),  # a reason is compared exactly, like an id
    ([""], "''"),
])
def test_a_reason_this_code_does_not_know_stops_a_draft(world, video_list, reasons, named):
    # RunItBack's format: a new reason may be added, and a tool treats one it does not know as blocking.
    write_video_list(video_list, [(VIDEO_ID, reasons)])
    for tool in (lambda: server.game_bounds(VIDEO_ID, 1), lambda: server.predict_segments(VIDEO_ID, 1),
                 lambda: server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])):
        with pytest.raises(ValueError, match=f"a reason this code does not know \\({named}\\)"):
            tool()
    assert not world.exists() or list(world.iterdir()) == []


def test_a_video_listed_twice_has_all_its_reasons_checked(world, video_list):
    write_video_list(video_list, [(VIDEO_ID, ["labelled"]), (VIDEO_ID, ["benchmark"])])
    with pytest.raises(ValueError, match="is a benchmark video"):
        server.game_bounds(VIDEO_ID, 1)


def test_a_video_the_list_calls_gold_is_not_drafted_as_a_training_video(world, video_list):
    # The list says gold, but the only label file here is a training one.
    write_video_list(video_list, [(VIDEO_ID, ["gold"])])
    with pytest.raises(ValueError, match="says 'TESTvideo01' is gold"):
        server.game_bounds(VIDEO_ID, 1)
    # The case the skeleton rules could not catch: a gold video given a skeleton that says training.
    (config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json").unlink()
    make_skeleton(role="training")
    with pytest.raises(ValueError, match="says 'TESTvideo01' is gold"):
        server.save_draft_labels(VIDEO_ID, 1, [seg(0.5, 4.2)])
    assert not world.exists() or list(world.iterdir()) == []


def test_a_gold_video_is_not_stopped_by_a_reason_this_code_does_not_know(world, video_list):
    # The gold rules already keep a gold video out of training; the list is for training videos.
    write_video_list(video_list, [(VIDEO_ID, ["gold", "holdout"])])
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    assert server.game_bounds(VIDEO_ID, 1)["role"] == "gold"


@pytest.mark.parametrize("content, message", [
    (None, "is missing"),
    ("not json", "cannot be read"),
    (json.dumps([]), "list_format None"),
    (json.dumps({"list_format": 2, "videos": []}), "list_format 2"),
    (json.dumps({"list_format": 1}), "no list of videos"),
    (json.dumps({"list_format": 1, "videos": ["TESTvideo01"]}), "an entry this code cannot read"),
    (json.dumps({"list_format": 1, "videos": [{"video_id": "TESTvideo01"}]}), "an entry this code cannot read"),
    (json.dumps({"list_format": 1, "videos": [{"video_id": 5, "reasons": ["benchmark"]}]}), "an entry this code cannot read"),
    (json.dumps({"list_format": 1, "videos": [{"video_id": "TESTvideo01", "reasons": "benchmark"}]}), "an entry this code cannot read"),
    (json.dumps({"list_format": 1, "videos": [{"video_id": "OTHERvideo1", "reasons": []}]}), "an entry this code cannot read"),
])
def test_no_training_video_is_drafted_while_the_list_cannot_be_read(world, video_list, content, message):
    if content is None:
        video_list.unlink()
    else:
        video_list.write_text(content)
    with pytest.raises(ValueError, match=message):
        server.game_bounds(VIDEO_ID, 1)
    with pytest.raises(ValueError, match="no training video is drafted"):
        server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])


def test_a_gold_video_does_not_need_the_list(world, video_list):
    video_list.unlink()
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    assert server.game_bounds(VIDEO_ID, 1)["warnings"] == []


def test_a_warning_about_the_list_is_returned_by_the_tools_and_leaves_the_bounds_alone(world, monkeypatch):
    monkeypatch.setattr(label_files, "video_list_warning", lambda: "the list may be out of date")
    assert server.game_bounds(VIDEO_ID, 1)["warnings"] == ["the list may be out of date"]
    make_skeleton(games=[(2, 4.2, 5.0)])
    game = config.SKELETONS_DIR / f"{VIDEO_ID}.json"
    data = json.loads(game.read_text())
    data["games"][0]["bounds_confirmed"] = True
    game.write_text(json.dumps(data))
    bounds = server.game_bounds(VIDEO_ID, 2)
    assert bounds["warnings"] == ["the list may be out of date", "Ignored a GO! at 3.0s"]
    assert bounds["skeleton_game"]["bounds_confirmed"] is True  # the warning is about the list, not these bounds
    refused = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0, "flying_kick")])
    assert refused["saved"] is False and refused["warnings"] == ["the list may be out of date"]
    saved = server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    assert saved["warnings"] == ["the list may be out of date"]
    assert "out of date" not in (world / f"{VIDEO_ID}_g1_draft.json").read_text()  # printed, never stored


# What a hand-label file says about the game itself (RunItBack: stage and both characters).

def edit_hand_game(**fields):
    path = config.GROUND_TRUTH_DIR / f"{VIDEO_ID}.json"
    data = json.loads(path.read_text())
    data["games"][0].update(fields)
    path.write_text(json.dumps(data))


def test_a_draft_keeps_the_stage_and_characters_of_a_game_in_the_hand_label_file(world):
    edit_hand_game(character_p1="shulk", character_p2="falco")
    assert server.game_bounds(VIDEO_ID, 1)["game_fields"] == {"character_p1": "shulk", "character_p2": "falco"}
    assert server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])["saved"] is True
    game = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())["games"][0]
    assert (game["stage"], game["character_p1"], game["character_p2"]) == ("battlefield", "shulk", "falco")


def test_a_gold_games_draft_keeps_its_characters_and_is_still_marked_gold(world):
    make_gold(world, labels=[{"start_sec": 1.0, "end_sec": 4.0, "class": "both_grounded"}])
    path = config.GOLD_LABELS_DIR / f"{VIDEO_ID}.json"
    data = json.loads(path.read_text())
    data["games"][0].update(character_p1="kazuya", character_p2="wolf")
    path.write_text(json.dumps(data))
    assert server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0, "one_airborne")])["saved"] is True
    draft = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())
    game = draft["games"][0]
    assert draft["role"] == "gold" and (game["character_p1"], game["character_p2"]) == ("kazuya", "wolf")
    assert [label["class"] for label in game["labels"]] == ["one_airborne"]  # the draft's own, not the hand labels


def test_a_draft_does_not_invent_a_character_the_hand_label_file_does_not_have(world):
    edit_hand_game(character_p1="shulk")
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    game = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())["games"][0]
    assert game["character_p1"] == "shulk" and "character_p2" not in game


def test_a_draft_takes_nothing_about_the_hand_labels_themselves(world):
    # Who labelled the game by hand, and how, describes labels the draft does not have.
    edit_hand_game(labelled_by=["handle-one"], mode="youtube", youtube_quality="hd720", status="labelled",
                   bounds_confirmed=True, a_field_added_later="x")
    assert server.game_bounds(VIDEO_ID, 1)["game_fields"] == {}
    server.save_draft_labels(VIDEO_ID, 1, [seg(1.0, 4.0)])
    game = json.loads((world / f"{VIDEO_ID}_g1_draft.json").read_text())["games"][0]
    assert set(game) == {"game_number", "stage", "start_sec", "end_sec", "produced_by", "labels"}
    assert [label["class"] for label in game["labels"]] == ["both_grounded"] and game["labels"][0]["source"] == "model"


def test_the_fields_that_describe_a_game_come_from_the_schema(world, tmp_path, monkeypatch):
    # A field RunItBack adds to its schema later is carried without a change here.
    # A schema that named the labels as such a field would still not get them.
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"group_fields": [{"id": "stage"}, {"id": "ruleset"}, {"id": "labels"}]}))
    monkeypatch.setattr(config, "SCHEMA_FILE", schema)
    edit_hand_game(ruleset="tournament", character_p1="shulk")
    assert server.game_bounds(VIDEO_ID, 1)["game_fields"] == {"ruleset": "tournament"}


def test_the_copied_schema_names_the_stage_and_both_characters():
    assert server._game_field_ids() == ["stage", "character_p1", "character_p2"]
