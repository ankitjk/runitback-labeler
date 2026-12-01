import json

import pytest

from labeler import config
from labeler import evaluate as ev
from labeler.classes import CLASSES

NEVER_FREE = dict(model_label="both_grounded")


def truth(*rows):
    return [{"start_sec": a, "end_sec": b, "class": c} for a, b, c in rows]


def model(*rows):
    return [{"start_sec": a, "end_sec": b, "model_label": c, "min_confidence": conf} for a, b, c, conf in rows]


def test_points_cover_every_tenth_of_a_second_that_a_human_labelled():
    t = truth((10.0, 10.5, "both_grounded"), (10.6, 11.0, "one_airborne"))  # 0.1 s gap at 10.5
    m = model((10.0, 11.0, "both_grounded", 0.9))
    points = ev.build_points(t, m, 10.0, 11.0)
    assert len(points) == 9
    assert [p["t"] for p in points][:2] == [10.05, 10.15]
    assert all(p["segment"] == 0 for p in points)


def test_accuracy_is_the_share_of_time_that_matches():
    t = truth((0.0, 1.0, "both_grounded"), (1.0, 2.0, "one_airborne"))
    m = model((0.0, 1.5, "both_grounded", 0.9), (1.5, 2.0, "one_airborne", 0.9))
    points = ev.build_points(t, m, 0.0, 2.0)
    assert ev.accuracy(points) == pytest.approx(0.75)


def test_per_class_recall_and_precision():
    t = truth((0.0, 1.0, "both_grounded"), (1.0, 2.0, "one_airborne"))
    m = model((0.0, 1.5, "both_grounded", 0.9), (1.5, 2.0, "one_airborne", 0.9))
    rows = {r["class"]: r for r in ev.per_class(ev.build_points(t, m, 0.0, 2.0))}
    assert rows["both_grounded"]["recall"] == pytest.approx(1.0)
    assert rows["both_grounded"]["precision"] == pytest.approx(10 / 15)
    assert rows["one_airborne"]["recall"] == pytest.approx(0.5)
    assert "respawning" not in rows


def test_segmentation_ceiling_uses_the_best_label_per_model_segment():
    # One model segment spans two human classes 70/30: the best it can score is 70%.
    t = truth((0.0, 0.7, "both_grounded"), (0.7, 1.0, "one_airborne"))
    m = model((0.0, 1.0, "respawning", 0.9))
    points = ev.build_points(t, m, 0.0, 1.0)
    assert ev.accuracy(points) == 0.0
    assert ev.segmentation_ceiling(points) == pytest.approx(0.7)


def test_sweep_counts_coverage_and_error():
    t = truth((0.0, 3.0, "both_grounded"))
    m = model((0.0, 1.0, "both_grounded", 0.9), (1.0, 2.0, "one_airborne", 0.5), (2.0, 3.0, "respawning", 0.95))
    points = ev.build_points(t, m, 0.0, 3.0)
    low, high = ev.sweep(points, m, [0.4, 0.8], frozenset({"respawning"}))
    # a class on the never-alone list is not accepted on the model's word, however confident
    assert low["accepted_segments"] == 2 and low["second_opinion_segments"] == 1
    assert low["coverage"] == pytest.approx(2 / 3) and low["auto_accept_error"] == pytest.approx(0.5)
    assert high["accepted_segments"] == 1 and high["auto_accept_error"] == 0.0


def test_sweep_with_nothing_accepted_has_no_error_rate():
    t = truth((0.0, 1.0, "both_grounded"))
    m = model((0.0, 1.0, "both_grounded", 0.2))
    row = ev.sweep(ev.build_points(t, m, 0.0, 1.0), m, [0.9])[0]
    assert row["coverage"] == 0.0 and row["auto_accept_error"] is None


@pytest.fixture
def training_video(tmp_path, monkeypatch):
    """A made-up label file for XUkRx6CpL04 in a temporary folder, so these tests need nothing from RunItBack."""
    truth_dir, gold_dir = tmp_path / "raw_labels", tmp_path / "gold_labels"
    truth_dir.mkdir()
    gold_dir.mkdir()
    monkeypatch.setattr(config, "GROUND_TRUTH_DIR", truth_dir)
    monkeypatch.setattr(config, "GOLD_LABELS_DIR", gold_dir)
    (truth_dir / "XUkRx6CpL04.json").write_text(json.dumps({
        "video_id": "XUkRx6CpL04",
        "games": [{"game_number": n, "start_sec": 10.0 * n, "end_sec": 10.0 * n + 10,
                   "labels": [{"start_sec": 10.0 * n, "end_sec": 10.0 * n + 10, "class": "both_grounded"}]}
                  for n in (1, 2, 3)],
    }))


def test_training_games_are_refused(training_video):
    with pytest.raises(ValueError, match="not an unseen game"):
        ev.load_truth("XUkRx6CpL04", 1)
    with pytest.raises(ValueError, match="not an unseen game"):
        ev.load_truth("XUkRx6CpL04", 2)


# What the old fixed settings amounted to: two classes never accepted alone, agreement accepted on every class.
OLD_RULE = config.AcceptRule(None, frozenset({"respawning", "one_on_ledge"}), frozenset(CLASSES))


def with_llm(segments, *labels):
    return [{**s, "llm_label": label, "llm_error": None if label else "bad"}
            for s, label in zip(segments, labels)]


def llm_case():
    # Human: grounded for 2 s, then airborne for 2 s. Four 1 s model segments, all unsure (0.3).
    t = truth((0.0, 2.0, "both_grounded"), (2.0, 4.0, "one_airborne"))
    m = model((0.0, 1.0, "both_grounded", 0.3), (1.0, 2.0, "respawning", 0.3),
              (2.0, 3.0, "respawning", 0.3), (3.0, 4.0, "both_grounded", 0.3))
    #                agree+right      disagree, LLM right  agree+wrong   no usable answer
    m = with_llm(m, "both_grounded", "both_grounded", "respawning", None)
    return ev.build_points(t, m, 0.0, 4.0), m


def test_llm_accuracy_counts_a_missing_answer_as_wrong():
    points, m = llm_case()
    assert ev.llm_accuracy(points, m) == pytest.approx(0.5)


def test_agreement_reports_how_often_both_are_wrong_together():
    points, m = llm_case()
    everything, grounded, respawning = ev.agreement(points, m)
    assert everything == {"where": "all classes", "sec": 2.0, "wrong_sec": 1.0, "error": pytest.approx(0.5)}
    assert grounded == {"where": "both_grounded", "sec": 1.0, "wrong_sec": 0.0, "error": 0.0}
    assert respawning == {"where": "respawning", "sec": 1.0, "wrong_sec": 1.0, "error": 1.0}


def agreed(cls, sec, wrong_sec):
    return {"where": cls, "sec": sec, "wrong_sec": wrong_sec, "error": wrong_sec / sec}


def test_agree_classes_need_a_low_error_and_enough_agreed_time():
    rows = [agreed("all classes", 40.0, 6.0), agreed("non_gameplay", 20.0, 0.0),
            agreed("one_airborne", 19.0, 6.0),   # too often wrong
            agreed("pre_game", 1.0, 0.0)]        # right, but 1 s is no measurement
    assert ev.choose_agree_classes(rows, 0.10, 2.0) == ["non_gameplay"]
    # exactly at the limit does not qualify: the rule is "under"
    assert ev.choose_agree_classes([rows[0], agreed("respawning", 10.0, 1.0)], 0.10, 2.0) == []


def test_agreed_time_for_counts_only_the_chosen_classes():
    rows = [agreed("all classes", 30.0, 7.0), agreed("non_gameplay", 20.0, 1.0), agreed("one_airborne", 10.0, 6.0)]
    assert ev.agreed_time_for(rows, ["non_gameplay"], 100.0) == {
        "sec": 20.0, "wrong_sec": 1.0, "error": pytest.approx(0.05), "coverage": pytest.approx(0.2)}
    # a chosen class the two never agreed on in this game adds nothing
    assert ev.agreed_time_for(rows, ["pre_game"], 100.0)["error"] is None


def test_the_agree_classes_come_from_the_first_game_only():
    def report(video, rows):
        r = game_report(video, "gold", [sweep_row(0.4, 40, 30)], [])
        r["llm"]["agreement"] = rows
        return r
    a = report("VID_A", [agreed("all classes", 30.0, 6.0), agreed("non_gameplay", 20.0, 0.0), agreed("one_airborne", 10.0, 6.0)])
    b = report("VID_B", [agreed("all classes", 30.0, 9.0), agreed("non_gameplay", 10.0, 3.0), agreed("one_airborne", 20.0, 0.0)])
    pair = ev.pair_report(a, b, 0.10)
    # Game B alone would have picked one_airborne. It has no say.
    assert pair["agree_classes"] == ["non_gameplay"]
    assert pair["games"]["checked_on"]["agree_classes"]["error"] == pytest.approx(0.3)
    text = ev.pair_markdown(pair)
    assert "Chosen classes: non_gameplay" in text and "ACCEPT_RULE_BY_MODEL" in text


def test_accuracy_away_from_edges_leaves_out_points_beside_a_human_boundary():
    t = truth((0.0, 1.0, "both_grounded"), (1.0, 2.0, "one_airborne"))
    m = model((0.0, 1.2, "both_grounded", 0.9), (1.2, 2.0, "one_airborne", 0.9))
    points = ev.build_points(t, m, 0.0, 2.0)
    assert ev.accuracy(points) == pytest.approx(18 / 20)        # wrong at 1.05 and 1.15
    away = ev.accuracy_away_from_edges(points, t)
    # dropped: 0.05, 0.95, 1.05, 1.95 (within 0.1 s of an edge at 0, 1 or 2); 1.15 stays, and is wrong
    assert away == {"sec": 1.6, "accuracy": pytest.approx(15 / 16)}


def test_llm_per_class_scores_the_llms_label():
    points, m = llm_case()
    rows = {r["class"]: r for r in ev.llm_report(points, m, "x", "v", OLD_RULE)["per_class"]}
    assert rows["both_grounded"]["recall"] == 1.0 and rows["both_grounded"]["precision"] == 1.0
    assert rows["one_airborne"]["recall"] == 0.0 and rows["respawning"]["precision"] == 0.0


def test_disagreement_counts_who_matched_the_human():
    points, m = llm_case()
    assert ev.disagreement(points, m) == {"sec": 1.0, "model_right_sec": 0.0, "llm_right_sec": 1.0, "neither_sec": 0.0}


def test_sweep_with_llm_accepts_agreements_and_leaves_the_rest_for_the_human():
    points, m = llm_case()
    (row,) = ev.sweep_with_llm(points, m, [0.4], OLD_RULE)
    assert row["accepted_model_alone"] == 0 and row["accepted_llm_agrees"] == 2 and row["left_for_human"] == 2
    assert row["coverage"] == pytest.approx(0.5) and row["auto_accept_error"] == pytest.approx(0.5)
    # With no threshold the confident-enough grounded segments are accepted on the model alone.
    (row,) = ev.sweep_with_llm(points, m, [0.0], OLD_RULE)
    assert row["accepted_model_alone"] == 2 and row["accepted_llm_agrees"] == 1 and row["left_for_human"] == 1
    # Agreement counts only on the rule's classes: both_grounded yes, respawning no.
    only_grounded = config.AcceptRule(agree_classes=frozenset({"both_grounded"}))
    (row,) = ev.sweep_with_llm(points, m, [0.4], only_grounded)
    assert row["accepted_llm_agrees"] == 1 and row["left_for_human"] == 3 and row["auto_accept_error"] == 0.0


def test_the_recorded_rule_row_is_what_the_routing_accepts_and_matches_the_agreement_rows():
    points, m = llm_case()
    rule = config.AcceptRule(agree_classes=frozenset({"both_grounded"}))
    report = ev.llm_report(points, m, "x", "v", rule)
    row = report["recorded_rule"]
    assert row["threshold"] is None and row["accepted_model_alone"] == 0 and row["accepted_llm_agrees"] == 1
    # The pair report's figure for the same classes is added up from the agreement rows. It must be the same.
    added_up = ev.agreed_time_for(report["agreement"], ["both_grounded"], 4.0)
    assert (row["accepted_sec"], row["wrong_sec"]) == (added_up["sec"], added_up["wrong_sec"])
    assert row["coverage"] == pytest.approx(added_up["coverage"])
    assert "no threshold; agreement accepted on: both_grounded" in "\n".join(ev._llm_markdown(report, 0.5, 0.8, ["both_grounded"]))


def test_the_llm_report_names_the_model_and_the_prompt():
    points, m = llm_case()
    report = ev.llm_report(points, m, "some-model", "v1_abcd1234", OLD_RULE)
    assert report["model_id"] == "some-model" and report["prompt_id"] == "v1_abcd1234"
    assert "some-model, prompt v1_abcd1234" in "\n".join(ev._llm_markdown(report, 0.5, 0.8, []))


def test_an_unusable_answer_is_neither_an_agreement_nor_a_disagreement():
    points, m = llm_case()
    m = [{**s, "llm_label": None} for s in m]
    assert ev.agreement(points, m)[0]["sec"] == 0.0
    assert ev.disagreement(points, m)["sec"] == 0.0


def model_folder(tmp_path, name, content=b"a model", run_record=None):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "scene_classifier.onnx").write_bytes(content)
    if run_record is not None:
        (folder / "run.json").write_text(run_record)
    return folder


def test_unseen_games_come_from_the_models_run_record(tmp_path):
    model = model_folder(tmp_path, "some_run", run_record='{"split": {"test_games": ["VID_a:3", "VID_b:1"]}}')
    assert ev.unseen_games(model) == {("VID_a", 3), ("VID_b", 1)}


def test_a_model_listed_in_config_ignores_a_run_record_in_its_folder(tmp_path, monkeypatch):
    # A file dropped into the folder must not be able to open up a training game.
    model = model_folder(tmp_path, "listed", run_record='{"split": {"test_games": ["XUkRx6CpL04:1"]}}')
    listed = {ev.model_file_sha256(model): frozenset({("XUkRx6CpL04", 3)})}
    monkeypatch.setattr(ev.config, "UNSEEN_GAMES_BY_MODEL", listed)
    assert ev.unseen_games(model) == {("XUkRx6CpL04", 3)}


def test_a_folder_name_alone_earns_nothing(tmp_path):
    assert ev.unseen_games(model_folder(tmp_path, "heldout_g3")) == frozenset()


def test_an_unknown_model_has_no_unseen_games_so_nothing_is_scored(tmp_path, monkeypatch, training_video):
    model = model_folder(tmp_path, "mystery")
    assert ev.unseen_games(model) == frozenset()
    assert ev.unseen_games(tmp_path / "no_such_folder") == frozenset()
    monkeypatch.setattr(ev.config, "MODEL_DIR", model)
    monkeypatch.setattr(ev.config, "MODEL_NAME", "mystery")
    with pytest.raises(ValueError, match="not an unseen game"):
        ev.load_truth("XUkRx6CpL04", 3)


# --- Gold videos: which model may be scored on which game ---

GOLD_VIDEO = "GOLDvideo01"
TRAIN_VIDEO = "TRAINvideo1"


@pytest.fixture
def label_folders(tmp_path, monkeypatch):
    """A training video with games 1-2 and a gold video with game 1, in temporary folders."""
    training, gold = tmp_path / "raw_labels", tmp_path / "gold_labels"
    training.mkdir()
    gold.mkdir()
    monkeypatch.setattr(ev.config, "GROUND_TRUTH_DIR", training)
    monkeypatch.setattr(ev.config, "GOLD_LABELS_DIR", gold)
    labels = [{"start_sec": 0.0, "end_sec": 1.0, "class": "both_grounded"}]
    games = [{"game_number": n, "start_sec": 0.0, "end_sec": 1.0, "labels": labels} for n in (1, 2)]
    (training / f"{TRAIN_VIDEO}.json").write_text(ev.json.dumps({"video_id": TRAIN_VIDEO, "games": games}))
    (gold / f"{GOLD_VIDEO}.json").write_text(ev.json.dumps({"video_id": GOLD_VIDEO, "role": "gold", "games": games[:1]}))
    return tmp_path


def use_model(monkeypatch, folder):
    monkeypatch.setattr(ev.config, "MODEL_DIR", folder)
    monkeypatch.setattr(ev.config, "MODEL_NAME", folder.name)


def run_record(train, test=()):
    return ev.json.dumps({"split": {"train_games": list(train), "test_games": list(test)}})


def test_a_gold_game_is_scored_when_the_model_trained_on_none_of_that_video(label_folders, monkeypatch):
    use_model(monkeypatch, model_folder(label_folders, "run", run_record=run_record([f"{TRAIN_VIDEO}:1", f"{TRAIN_VIDEO}:2"])))
    assert ev.check_may_score(GOLD_VIDEO, 1) == "gold"
    assert ev.load_truth(GOLD_VIDEO, 1)[0]["class"] == "both_grounded"


def test_a_gold_game_is_refused_when_the_model_trained_on_any_game_of_that_video(label_folders, monkeypatch):
    # Game 2 of the gold video was trained on: game 1 is no longer unseen-video data for this model.
    use_model(monkeypatch, model_folder(label_folders, "run", run_record=run_record([f"{GOLD_VIDEO}:2"])))
    with pytest.raises(ValueError, match="trained on"):
        ev.check_may_score(GOLD_VIDEO, 1)


def test_a_gold_game_is_refused_when_nothing_records_the_models_training(label_folders, monkeypatch):
    use_model(monkeypatch, model_folder(label_folders, "no_record"))
    with pytest.raises(ValueError, match="nothing records"):
        ev.check_may_score(GOLD_VIDEO, 1)
    # A run record that lists only held-out games says nothing about training either.
    use_model(monkeypatch, model_folder(label_folders, "old_record", run_record='{"split": {"test_games": []}}'))
    with pytest.raises(ValueError, match="nothing records"):
        ev.check_may_score(GOLD_VIDEO, 1)
    # An empty list is not a record: it would open every gold video to the model.
    use_model(monkeypatch, model_folder(label_folders, "empty_record", content=b"another", run_record=run_record([])))
    with pytest.raises(ValueError, match="nothing records"):
        ev.check_may_score(GOLD_VIDEO, 1)


def test_a_gold_video_cannot_be_passed_off_under_another_spelling_of_its_id(label_folders, monkeypatch):
    use_model(monkeypatch, model_folder(label_folders, "run", run_record=run_record([f"{GOLD_VIDEO}:2"])))
    with pytest.raises(ValueError):  # refused whether or not the file system ignores letter case
        ev.check_may_score(GOLD_VIDEO.lower(), 1)


def test_a_listed_models_training_games_come_from_config_not_from_a_file_in_its_folder(label_folders, monkeypatch):
    model = model_folder(label_folders, "listed", run_record=run_record([f"{TRAIN_VIDEO}:1"]))
    use_model(monkeypatch, model)
    monkeypatch.setattr(ev.config, "TRAINED_GAMES_BY_MODEL", {ev.model_file_sha256(model): frozenset({(GOLD_VIDEO, 1)})})
    with pytest.raises(ValueError, match="trained on"):
        ev.check_may_score(GOLD_VIDEO, 1)


def test_a_training_videos_game_still_needs_to_be_held_out(label_folders, monkeypatch):
    use_model(monkeypatch, model_folder(label_folders, "run", run_record=run_record([f"{TRAIN_VIDEO}:1"], [f"{TRAIN_VIDEO}:2"])))
    assert ev.check_may_score(TRAIN_VIDEO, 2) == "training"
    with pytest.raises(ValueError, match="not an unseen game"):
        ev.check_may_score(TRAIN_VIDEO, 1)


def test_the_real_heldout_model_is_listed_as_trained_on_games_1_and_2():
    assert ev.config.TRAINED_GAMES_BY_MODEL[ev.config.HELDOUT_G3_SHA256] == {("XUkRx6CpL04", 1), ("XUkRx6CpL04", 2)}


# --- The threshold: chosen on one game, checked on another ---

def sweep_row(threshold, accepted_sec, wrong_sec, segments=1):
    return {"threshold": threshold, "accepted_segments": segments, "second_opinion_segments": 0,
            "coverage": accepted_sec / 100, "accepted_sec": accepted_sec, "wrong_sec": wrong_sec,
            "auto_accept_error": wrong_sec / accepted_sec if accepted_sec else None}


def test_the_chosen_threshold_is_the_lowest_whose_accepted_time_is_under_the_limit():
    rows = [sweep_row(0.0, 100, 30), sweep_row(0.3, 60, 9), sweep_row(0.4, 40, 3), sweep_row(0.5, 20, 0)]
    assert ev.choose_threshold(rows, 0.10) == 0.4          # 0.3 is 15% wrong, 0.4 is 7.5%
    assert ev.choose_threshold(rows, 0.20) == 0.3
    assert ev.choose_threshold(list(reversed(rows)), 0.10) == 0.4  # the order of the rows does not matter


def test_exactly_at_the_limit_is_not_under_it():
    assert ev.choose_threshold([sweep_row(0.3, 50, 5), sweep_row(0.4, 40, 3)], 0.10) == 0.4


def test_no_threshold_is_chosen_when_none_qualifies():
    assert ev.choose_threshold([sweep_row(0.3, 60, 30), sweep_row(0.9, 0, 0)], 0.10) is None  # nothing accepted is no evidence


def game_report(video, role, rows, llm_rows=None):
    report = {"video_id": video, "game_number": 1, "role": role, "labelled_sec": 100.0, "sample_fps": 2,
              "scene_model": "m", "scene_model_sha256": "abc", "sweep": rows}
    if llm_rows is not None:
        report["llm"] = {"sweep": llm_rows, "agreement": [{"where": "all classes", "sec": 40.0, "wrong_sec": 8.0, "error": 0.2}]}
    return report


def test_the_pair_report_chooses_on_the_first_game_only_and_reads_the_second():
    a = game_report("VID_A", "gold", [sweep_row(0.3, 60, 9), sweep_row(0.4, 40, 2)])
    b = game_report("VID_B", "gold", [sweep_row(0.3, 50, 2), sweep_row(0.4, 30, 9)])
    pair = ev.pair_report(a, b, 0.10)
    # Game B alone would have picked 0.3. It has no say: 0.4 comes from game A.
    assert pair["threshold"] == 0.4
    assert pair["games"]["chosen_on"]["model_alone"]["auto_accept_error"] == pytest.approx(0.05)
    assert pair["games"]["checked_on"]["model_alone"]["auto_accept_error"] == pytest.approx(0.3)
    text = ev.pair_markdown(pair)
    assert "Chosen threshold: 0.40" in text and "30.0%" in text and "VID_B game 1 (gold)" in text
    assert "changes nothing" in text


def test_the_pair_report_says_so_when_no_threshold_qualifies():
    a = game_report("VID_A", "gold", [sweep_row(0.3, 60, 30)])
    pair = ev.pair_report(a, game_report("VID_B", "gold", [sweep_row(0.3, 50, 0)]), 0.10)
    assert pair["threshold"] is None and "model_alone" not in pair["games"]["checked_on"]
    assert "No threshold meets the rule" in ev.pair_markdown(pair)


def test_the_pair_report_carries_the_llm_rows_when_an_llm_was_used():
    llm_row = {"threshold": 0.4, "accepted_model_alone": 3, "accepted_llm_agrees": 5, "left_for_human": 9,
               "coverage": 0.5, "accepted_sec": 50.0, "wrong_sec": 10.0, "auto_accept_error": 0.2}
    a = game_report("VID_A", "gold", [sweep_row(0.4, 40, 2)], [llm_row])
    b = game_report("VID_B", "gold", [sweep_row(0.4, 30, 9)], [llm_row])
    pair = ev.pair_report(a, b, 0.10)
    assert pair["games"]["checked_on"]["with_llm"]["accepted_llm_agrees"] == 5
    assert pair["games"]["checked_on"]["agreement"]["error"] == 0.2
    assert "LLM agrees" in ev.pair_markdown(pair)


def test_the_threshold_cannot_be_checked_on_the_game_it_was_chosen_on():
    import asyncio

    with pytest.raises(ValueError, match="different game"):
        asyncio.run(ev.run_pair(("VID_A", 1), ("VID_A", 1), None, None))


def test_a_pair_is_refused_before_any_work_if_either_game_may_not_be_scored(label_folders, monkeypatch):
    import asyncio

    use_model(monkeypatch, model_folder(label_folders, "run", run_record=run_record([f"{TRAIN_VIDEO}:1"], [f"{TRAIN_VIDEO}:2"])))
    with pytest.raises(ValueError, match="not an unseen game"):
        asyncio.run(ev.run_pair((GOLD_VIDEO, 1), (TRAIN_VIDEO, 1), None, None))


def test_parse_game():
    assert ev.parse_game("XUkRx6CpL04:3") == ("XUkRx6CpL04", 3)
    for bad in ("XUkRx6CpL04", "3", ":3", "XUkRx6CpL04:three"):
        with pytest.raises(ValueError):
            ev.parse_game(bad)


def test_the_sweep_reaches_high_thresholds():
    assert 0.8 in ev.SWEEP_THRESHOLDS and max(ev.SWEEP_THRESHOLDS) == 0.95
