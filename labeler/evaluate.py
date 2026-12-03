"""Score the pipeline against the human labels for an unseen game.

    uv run python -m labeler.evaluate --game 3
    uv run python -m labeler.evaluate --choose-on VIDEO_A:1 --check-on VIDEO_B:1

The second form chooses the confidence threshold on one game and reports what
it gives on another, so the reported error is not from the game it was tuned on.

This is the one module outside the MCP server that reads the human labels. It
is a measuring tool, not part of the pipeline: nothing it reads flows back
into a draft.
"""

import argparse
import asyncio
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from labeler import config, label_files, routing
from labeler.classes import CLASSES
from labeler.graph import frame_time
from labeler.guardrails import model_file_sha256
from labeler.mcp_client import LabelerClient

GRID_SEC = 0.1  # the labelling GUI rounded labels to 0.1 s when most of game 3's were made
SWEEP_THRESHOLDS = [0.0] + [round(0.15 + 0.05 * i, 2) for i in range(17)]  # 0, then 0.15 ... 0.95


def unseen_games(model_dir: Path | None = None) -> frozenset:
    """The (video, game) pairs the model in this folder never trained on.

    The model is identified by the hash of its file. The table in config is
    checked first, so a listed model cannot be given other games by a file
    placed in its folder. Only an unlisted model is looked up in the run record
    RunItBack writes beside it (run.json, held-out games as "VIDEO:GAME").
    No model file, or a model in neither: no games, so nothing can be scored.
    """
    model_dir = Path(model_dir or config.MODEL_DIR)
    sha = model_file_sha256(model_dir)
    if sha is None:
        return frozenset()
    if sha in config.UNSEEN_GAMES_BY_MODEL:
        return config.UNSEEN_GAMES_BY_MODEL[sha]
    record = model_dir / "run.json"
    if not record.exists():
        return frozenset()
    games = set()
    for entry in json.loads(record.read_text())["split"]["test_games"]:
        video, _, number = entry.rpartition(":")
        games.add((video, int(number)))
    return frozenset(games)


def trained_games(model_dir: Path | None = None) -> frozenset | None:
    """The (video, game) pairs the model trained on, or None if nothing records them.

    Looked up like unseen_games: the table in config first, by the model file's
    hash, then split.train_games in run.json (training and validation games).
    """
    model_dir = Path(model_dir or config.MODEL_DIR)
    sha = model_file_sha256(model_dir)
    if sha is None:
        return None
    if sha in config.TRAINED_GAMES_BY_MODEL:
        return config.TRAINED_GAMES_BY_MODEL[sha]
    record = model_dir / "run.json"
    if not record.exists():
        return None
    entries = json.loads(record.read_text()).get("split", {}).get("train_games")
    if not isinstance(entries, list) or not entries:
        return None  # an empty list is no record: every model trained on something
    games = set()
    for entry in entries:
        video, _, number = entry.rpartition(":")
        games.add((video, int(number)))
    return frozenset(games)


def check_may_score(video_id: str, game_number: int, model_dir: Path | None = None) -> str:
    """Refuse a game the model must not be scored on. Returns the video's role.

    A training video's game: only if the model never trained on that game.
    A gold video's game: only if the label file says gold (label_files checks
    that) and the model's record shows it trained on no game of that video.
    """
    _, role = label_files.load(video_id)
    if role == label_files.GOLD:
        trained = trained_games(model_dir)
        if trained is None:
            raise ValueError(
                f"nothing records which games the model {config.MODEL_NAME} trained on, "
                f"so it cannot be scored on the gold video {video_id}"
            )
        if video_id in {video for video, _ in trained}:
            raise ValueError(
                f"the model {config.MODEL_NAME} trained on {video_id}, so that video is not gold for it"
            )
    elif (video_id, game_number) not in unseen_games(model_dir):
        raise ValueError(
            f"game {game_number} of {video_id} is not an unseen game for the model "
            f"{config.MODEL_NAME}; scoring it would give a number that means nothing"
        )
    return role


def load_truth(video_id: str, game_number: int) -> list[dict]:
    check_may_score(video_id, game_number)
    truth, _ = label_files.load(video_id)
    labels = label_files.find_game(truth, video_id, game_number).get("labels")
    if not labels:
        raise ValueError(f"game {game_number} of {video_id} has no human labels")
    return labels


def _label_at(labels: list[dict], t: float, key: str):
    """Return (index, label) of the segment covering time t, or (None, None)."""
    for index, label in enumerate(labels):
        if label["start_sec"] <= t < label["end_sec"]:
            return index, label[key]
    return None, None


def build_points(truth: list[dict], segments: list[dict], start: float, end: float) -> list[dict]:
    """One point per 0.1 s of the game that a human labelled: the true class and the model's segment."""
    points = []
    for tenth in range(math.ceil(start / GRID_SEC - 1e-9), math.floor(end / GRID_SEC + 1e-9)):
        t = (tenth + 0.5) * GRID_SEC
        _, true_class = _label_at(truth, t, "class")
        segment_index, model_label = _label_at(segments, t, "model_label")
        if true_class is None or segment_index is None:
            continue  # a moment no human labelled, or outside the model's segments
        points.append({"t": round(t, 2), "truth": true_class, "model": model_label, "segment": segment_index})
    return points


def accuracy(points: list[dict]) -> float:
    return sum(p["truth"] == p["model"] for p in points) / len(points) if points else 0.0


def accuracy_away_from_edges(points: list[dict], truth: list[dict], margin: float = GRID_SEC) -> dict:
    """Accuracy leaving out the points within `margin` of where a human label starts or ends.

    Those points sit on a scene change, where a segment made from 2 frames a
    second is often wrong by timing alone. This figure shows the labels' quality
    with most of that timing error taken out; it is not a replacement for the
    all-game-time figure.
    """
    edges = sorted({label[key] for label in truth for key in ("start_sec", "end_sec")})
    kept = [p for p in points if all(abs(p["t"] - edge) > margin + 1e-9 for edge in edges)]
    return {"sec": round(len(kept) * GRID_SEC, 1), "accuracy": accuracy(kept)}


def per_class(points: list[dict], given=lambda p: p["model"]) -> list[dict]:
    """Recall and precision by time for each class. `given` picks the label being scored at a point."""
    rows = []
    for cls in CLASSES:
        true_n = sum(p["truth"] == cls for p in points)
        predicted_n = sum(given(p) == cls for p in points)
        correct = sum(p["truth"] == cls and given(p) == cls for p in points)
        if true_n == 0 and predicted_n == 0:
            continue
        rows.append({
            "class": cls,
            "true_sec": round(true_n * GRID_SEC, 1),
            "predicted_sec": round(predicted_n * GRID_SEC, 1),
            "recall": correct / true_n if true_n else None,
            "precision": correct / predicted_n if predicted_n else None,
        })
    return rows


def segmentation_ceiling(points: list[dict]) -> float:
    """Accuracy if every model segment were given its best possible single label."""
    by_segment: dict[int, Counter] = {}
    for p in points:
        by_segment.setdefault(p["segment"], Counter())[p["truth"]] += 1
    best = sum(counts.most_common(1)[0][1] for counts in by_segment.values())
    return best / len(points) if points else 0.0


def sweep(points: list[dict], segments: list[dict], thresholds: list[float], never_alone=frozenset()) -> list[dict]:
    """For each threshold: how much is accepted on the model's word, and how much of that is wrong."""
    rows = []
    for threshold in thresholds:
        accepted = {
            i for i, s in enumerate(segments)
            if routing.after_predict(s, threshold, never_alone) == "accept"
        }
        accepted_points = [p for p in points if p["segment"] in accepted]
        wrong = sum(p["truth"] != p["model"] for p in accepted_points)
        rows.append({
            "threshold": threshold,
            "accepted_segments": len(accepted),
            "second_opinion_segments": len(segments) - len(accepted),
            "coverage": len(accepted_points) / len(points),
            "accepted_sec": round(len(accepted_points) * GRID_SEC, 1),
            "wrong_sec": round(wrong * GRID_SEC, 1),
            "auto_accept_error": wrong / len(accepted_points) if accepted_points else None,
        })
    return rows


def llm_accuracy(points: list[dict], segments: list[dict]) -> float:
    """Accuracy if every segment took the LLM's label. A segment with no usable LLM answer counts as wrong."""
    return sum(segments[p["segment"]].get("llm_label") == p["truth"] for p in points) / len(points) if points else 0.0


def _time_and_error(points: list[dict]) -> dict:
    wrong = sum(p["truth"] != p["model"] for p in points)
    return {
        "sec": round(len(points) * GRID_SEC, 1),
        "wrong_sec": round(wrong * GRID_SEC, 1),
        "error": wrong / len(points) if points else None,
    }


_llm_verdict = routing.llm_verdict  # the same function the graph's routing uses


def agreement(points: list[dict], segments: list[dict]) -> list[dict]:
    """Where the model and the LLM give the same class: how much time, and how much of it is wrong."""
    agreed = [p for p in points if _llm_verdict(segments[p["segment"]]) == "agree"]
    rows = [{"where": "all classes", **_time_and_error(agreed)}]
    for cls in CLASSES:
        of_class = [p for p in agreed if p["model"] == cls]
        if of_class:
            rows.append({"where": cls, **_time_and_error(of_class)})
    return rows


def choose_agree_classes(rows: list[dict], max_error: float, min_sec: float) -> list[str]:
    """The classes whose agreed time is under max_error wrong, from agreement() rows.

    A class needs at least min_sec of agreed time to qualify: an error rate
    measured on a second or two says nothing.
    """
    return [
        row["where"] for row in rows[1:]
        if row["sec"] >= min_sec and row["error"] < max_error
    ]


def agreed_time_for(rows: list[dict], classes: list[str], labelled_sec: float) -> dict:
    """What accepting agreement on only these classes gives, from one game's agreement() rows."""
    chosen = [row for row in rows[1:] if row["where"] in classes]
    sec = round(sum(row["sec"] for row in chosen), 1)
    wrong = round(sum(row["wrong_sec"] for row in chosen), 1)
    return {
        "sec": sec,
        "wrong_sec": wrong,
        "error": wrong / sec if sec else None,
        "coverage": sec / labelled_sec if labelled_sec else None,
    }


def disagreement(points: list[dict], segments: list[dict]) -> dict:
    """Where both gave a class and the classes differ: who matches the human more often."""
    differ = [p for p in points if _llm_verdict(segments[p["segment"]]) == "disagree"]
    model_right = sum(p["truth"] == p["model"] for p in differ)
    llm_right = sum(p["truth"] == segments[p["segment"]]["llm_label"] for p in differ)
    return {
        "sec": round(len(differ) * GRID_SEC, 1),
        "model_right_sec": round(model_right * GRID_SEC, 1),
        "llm_right_sec": round(llm_right * GRID_SEC, 1),
        "neither_sec": round((len(differ) - model_right - llm_right) * GRID_SEC, 1),
    }


def sweep_with_llm(points: list[dict], segments: list[dict], thresholds: list[float], rule: config.AcceptRule) -> list[dict]:
    """Like sweep(), with the LLM step added: a segment is also accepted when the LLM agrees
    with the model on one of the rule's agree_classes."""
    rows = []
    for threshold in thresholds:
        model_alone, agreed = set(), set()
        for i, s in enumerate(segments):
            if routing.after_predict(s, threshold, rule.never_alone) == "accept":
                model_alone.add(i)
            elif routing.after_llm(s, 0, config.MAX_QUESTIONS, rule.agree_classes) == "accept":
                agreed.add(i)
        accepted_points = [p for p in points if p["segment"] in model_alone | agreed]
        result = _time_and_error(accepted_points)
        rows.append({
            "threshold": threshold,
            "accepted_model_alone": len(model_alone),
            "accepted_llm_agrees": len(agreed),
            "left_for_human": len(segments) - len(model_alone) - len(agreed),
            "coverage": len(accepted_points) / len(points),
            "accepted_sec": result["sec"],
            "wrong_sec": result["wrong_sec"],
            "auto_accept_error": result["error"],
        })
    return rows


def llm_report(points: list[dict], segments: list[dict], model_id: str, prompt_id: str, rule: config.AcceptRule) -> dict:
    return {
        "model_id": model_id,
        "prompt_id": prompt_id,
        "accuracy": llm_accuracy(points, segments),
        "per_class": per_class(points, lambda p: segments[p["segment"]].get("llm_label")),
        "finishing_blow_segments": sum(s.get("llm_label") == "finishing_blow" for s in segments),
        "failed_check_segments": sum(s.get("llm_error") is not None for s in segments),
        "agreement": agreement(points, segments),
        "disagreement": disagreement(points, segments),
        "sweep": sweep_with_llm(points, segments, SWEEP_THRESHOLDS, rule),
        # What the pipeline accepts today for this model: the recorded rule, threshold included.
        "recorded_rule": sweep_with_llm(points, segments, [rule.threshold], rule)[0],
    }


def sampled_frame_accuracy(truth: list[dict], prediction: dict, segments: list[dict]) -> dict:
    """Accuracy at the exact times the model looked at (comparable in kind to test_metrics.json)."""
    step = 1.0 / prediction["sample_fps"]
    hits = total = 0
    for i in range(prediction["n_frames"]):
        t = prediction["start_sec"] + (i + 0.5) * step
        _, true_class = _label_at(truth, t, "class")
        _, model_label = _label_at(segments, t, "model_label")
        if true_class is None:
            continue
        total += 1
        hits += true_class == model_label
    return {"frames": total, "correct": hits, "accuracy": hits / total if total else 0.0}


def choose_threshold(rows: list[dict], max_error: float) -> float | None:
    """The lowest threshold in a sweep whose accepted time is under max_error wrong.

    The lowest, because it accepts the most. None if no threshold qualifies:
    then nothing should be accepted on the model's word alone.
    """
    for row in sorted(rows, key=lambda r: r["threshold"]):
        if row["auto_accept_error"] is not None and row["auto_accept_error"] < max_error:
            return row["threshold"]
    return None


def _row_at(rows: list[dict], threshold: float) -> dict:
    return next(row for row in rows if row["threshold"] == threshold)


def pair_report(chosen_on: dict, checked_on: dict, max_error: float) -> dict:
    """Choose the threshold on one game's report and read off what it gives on the other's.

    The choice uses only the first game and the model alone. The second game
    is the honest number: nothing about it influenced the choice.
    """
    threshold = choose_threshold(chosen_on["sweep"], max_error)
    agree_classes = None
    if "llm" in chosen_on and "llm" in checked_on:
        agree_classes = choose_agree_classes(chosen_on["llm"]["agreement"], max_error, config.MIN_AGREED_SEC)
    result = {
        "scene_model": chosen_on.get("scene_model"),
        "scene_model_sha256": chosen_on.get("scene_model_sha256"),
        "max_error": max_error,
        "threshold": threshold,
        "agree_classes": agree_classes,
        "min_agreed_sec": config.MIN_AGREED_SEC,
        "games": {},
    }
    for name, report in (("chosen_on", chosen_on), ("checked_on", checked_on)):
        game = {key: report.get(key) for key in ("video_id", "game_number", "role", "labelled_sec", "sample_fps")}
        if threshold is not None:
            game["model_alone"] = _row_at(report["sweep"], threshold)
            if "llm" in report:
                game["with_llm"] = _row_at(report["llm"]["sweep"], threshold)
        if "llm" in report:
            game["agreement"] = report["llm"]["agreement"][0]
        if agree_classes is not None:
            game["agree_classes"] = agreed_time_for(report["llm"]["agreement"], agree_classes, report["labelled_sec"])
        result["games"][name] = game
    return result


def pair_markdown(pair: dict) -> str:
    a, b = pair["games"]["chosen_on"], pair["games"]["checked_on"]

    def name(game: dict) -> str:
        return f"{game['video_id']} game {game['game_number']} ({game['role']})"

    lines = [
        "# Threshold: chosen on one game, checked on another",
        "",
        f"Scene model: {pair['scene_model']} ({str(pair['scene_model_sha256'])[:12]}).",
        f"Chosen on: {name(a)}. Checked on: {name(b)}.",
        "",
        f"Rule: the lowest threshold in the sweep whose accepted time is under {pair['max_error']:.0%} wrong "
        "on the first game, counting only segments accepted on the model's word alone.",
        "",
    ]
    if pair["threshold"] is None:
        lines += [
            "**No threshold meets the rule on the first game.** Nothing should be accepted on this "
            "model's word alone, so there is nothing to check on the second game.",
        ]
    else:
        lines += [
            "**Chosen threshold: "
            + ("none needed (0.00): every segment the rule allows is accepted**" if pair["threshold"] == 0
               else f"{pair['threshold']:.2f}**"),
            "",
            "The first row is the game the threshold was fitted to, so its error is optimistic. "
            "The second row is the one to quote.",
            "",
            "| Game | Accepted on the model alone | Share of game time | Accepted (s) | Wrong (s) | Error |",
            "|---|---|---|---|---|---|",
        ]
        for label, game in (("Chosen on", a), ("Checked on", b)):
            row = game["model_alone"]
            lines.append(
                f"| {label}: {name(game)} | {row['accepted_segments']} segments | {_pct(row['coverage'])} "
                f"| {row['accepted_sec']} | {row['wrong_sec']} | {_pct(row['auto_accept_error'])} |"
            )
        if "with_llm" in a and "with_llm" in b:
            lines += [
                "",
                "With the LLM step added (accepted = the model alone, or the LLM asked and agreeing on a class recorded for this model):",
                "",
                "| Game | Model alone | LLM agrees | Left for the human | Share of game time | Accepted (s) | Wrong (s) | Error |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for label, game in (("Chosen on", a), ("Checked on", b)):
                row = game["with_llm"]
                lines.append(
                    f"| {label}: {name(game)} | {row['accepted_model_alone']} | {row['accepted_llm_agrees']} "
                    f"| {row['left_for_human']} | {_pct(row['coverage'])} | {row['accepted_sec']} "
                    f"| {row['wrong_sec']} | {_pct(row['auto_accept_error'])} |"
                )
    if "agreement" in a and "agreement" in b:
        lines += [
            "",
            "Where the model and the LLM give the same class, whatever the threshold:",
            "",
            "| Game | Agreed (s) | Wrong (s) | Error |",
            "|---|---|---|---|",
        ]
        for label, game in (("Chosen on", a), ("Checked on", b)):
            row = game["agreement"]
            lines.append(f"| {label}: {name(game)} | {row['sec']} | {row['wrong_sec']} | {_pct(row['error'])} |")
    if pair.get("agree_classes") is not None:
        classes = pair["agree_classes"]
        lines += [
            "",
            "## Classes safe to accept when the model and the LLM agree",
            "",
            f"Rule: a class qualifies if, on the first game, the two agreed on it for at least "
            f"{pair['min_agreed_sec']} s and under {pair['max_error']:.0%} of that time was wrong.",
            "",
        ]
        if not classes:
            lines.append("**No class meets the rule on the first game.**")
        else:
            lines += [
                f"**Chosen classes: {', '.join(classes)}**",
                "",
                "Accepting agreement on those classes only. The second row is the one to quote.",
                "",
                "| Game | Share of game time | Accepted (s) | Wrong (s) | Error |",
                "|---|---|---|---|---|",
            ]
            for label, game in (("Chosen on", a), ("Checked on", b)):
                row = game["agree_classes"]
                lines.append(
                    f"| {label}: {name(game)} | {_pct(row['coverage'])} | {row['sec']} "
                    f"| {row['wrong_sec']} | {_pct(row['error'])} |"
                )
    lines += [
        "",
        "This report changes nothing. The pipeline accepts on a threshold, or on agreement for a class, "
        "only once a person records it in `ACCEPT_RULE_BY_MODEL` in `labeler/config.py`, under the model's hash.",
    ]
    return "\n".join(lines) + "\n"


def _pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def to_markdown(report: dict) -> str:
    lines = [
        f"# Evaluation: {report['video_id']} game {report['game_number']}"
        + (" (gold video)" if report.get("role") == label_files.GOLD else ""),
        "",
        f"Compared every {GRID_SEC} s of the game with the human labels: "
        f"{report['labelled_sec']} s labelled, {report['segments']} model segments "
        f"(sampled at {report['sample_fps']} frames per second). "
        f"Scene model: {report.get('scene_model', 'not recorded')}.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Model-only accuracy, all game time | {_pct(report['model_accuracy'])} |",
        f"| Model-only accuracy, at the {report['sampled']['frames']} sampled frames | {_pct(report['sampled']['accuracy'])} |",
        f"| Model-only accuracy, leaving out points within {GRID_SEC} s of a human label's edge "
        f"({report['away_from_edges']['sec']} s kept) | {_pct(report['away_from_edges']['accuracy'])} |",
        f"| Segmentation ceiling (best single label per model segment) | {_pct(report['segmentation_ceiling'])} |",
        "",
        "## Per class (by time)",
        "",
        "| Class | True (s) | Predicted (s) | Recall | Precision |",
        "|---|---|---|---|---|",
    ]
    for row in report["per_class"]:
        lines.append(f"| {row['class']} | {row['true_sec']} | {row['predicted_sec']} | {_pct(row['recall'])} | {_pct(row['precision'])} |")
    rule = report.get("accept_rule") or {"threshold": None, "never_alone": [], "agree_classes": []}
    never = ", ".join(rule["never_alone"])
    lines += [
        "",
        "## Threshold sweep",
        "",
        "What each threshold would give: a segment counts as accepted on the model's word if its "
        "lowest frame confidence is at or above the threshold"
        + (f" and its label is not one of: {never} (recorded for this model as never accepted alone). " if never else ". ")
        + (
            f"The threshold recorded for this model is {rule['threshold']:.2f}. If it was chosen on this game, the error at that threshold is optimistic."
            if rule["threshold"] is not None
            else "No threshold is recorded for this model, so the pipeline accepts nothing on its word alone."
        ),
        "",
        "| Threshold | Accepted segments | Sent for a second opinion | Coverage (share of time accepted) | Accepted (s) | Wrong (s) | Auto-accept error |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["sweep"]:
        name = "none" if row["threshold"] == 0 else f"{row['threshold']:.2f}"
        lines.append(
            f"| {name} | {row['accepted_segments']} | {row['second_opinion_segments']} | {_pct(row['coverage'])} "
            f"| {row['accepted_sec']} | {row['wrong_sec']} | {_pct(row['auto_accept_error'])} |"
        )
    if "llm" in report:
        lines += _llm_markdown(report["llm"], report["model_accuracy"], report["segmentation_ceiling"], rule["agree_classes"])
    return "\n".join(lines) + "\n"


def _recorded_rule_lines(row: dict, agree_classes: list[str]) -> list[str]:
    threshold = "no threshold" if row["threshold"] is None else f"threshold {row['threshold']:.2f}"
    return [
        f"The rule recorded for this model ({threshold}; agreement accepted on: "
        f"{', '.join(agree_classes) or 'no class'}) accepts {row['accepted_model_alone']} segments on the model "
        f"alone and {row['accepted_llm_agrees']} on agreement, and leaves {row['left_for_human']} for the human: "
        f"{_pct(row['coverage'])} of game time ({row['accepted_sec']} s), {row['wrong_sec']} s of it wrong "
        f"({_pct(row['auto_accept_error'])}). If the rule was chosen on this game, that error is optimistic.",
    ]


def _llm_markdown(llm: dict, model_accuracy: float, ceiling: float, agree_classes: list[str]) -> list[str]:
    d = llm["disagreement"]
    lines = [
        "",
        f"## With the first-opinion LLM ({llm['model_id']}, prompt {llm['prompt_id']})",
        "",
        "The LLM was shown the middle frame of every segment, once. Its class is worked out by code "
        "from the screen and the player states it reports.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| LLM-only accuracy, all game time (every segment takes the LLM's class) | {_pct(llm['accuracy'])} |",
        f"| Model-only accuracy, for comparison | {_pct(model_accuracy)} |",
        f"| Most any labels could score with these segments (segmentation ceiling) | {_pct(ceiling)} |",
        f"| Segments the LLM labelled finishing_blow | {llm['finishing_blow_segments']} |",
        f"| Segments where the LLM's answer failed the checks | {llm['failed_check_segments']} |",
        "",
        "### LLM only, per class (by time)",
        "",
        "| Class | True (s) | Predicted (s) | Recall | Precision |",
        "|---|---|---|---|---|",
        *(
            f"| {row['class']} | {row['true_sec']} | {row['predicted_sec']} | {_pct(row['recall'])} | {_pct(row['precision'])} |"
            for row in llm["per_class"]
        ),
        "",
        "### When the model and the LLM agree",
        "",
        "By the class they agreed on. Classes they never agreed on are left out.",
        "",
        "| Class | Agreed (s) | Wrong (s) | Error |",
        "|---|---|---|---|",
    ]
    for row in llm["agreement"]:
        lines.append(f"| {row['where']} | {row['sec']} | {row['wrong_sec']} | {_pct(row['error'])} |")
    lines += [
        "",
        "### When they disagree",
        "",
        f"They gave different classes for {d['sec']} s. The model matched the human for "
        f"{d['model_right_sec']} s, the LLM for {d['llm_right_sec']} s, and neither for {d['neither_sec']} s.",
        "",
        "### What the recorded rule accepts",
        "",
        *_recorded_rule_lines(llm["recorded_rule"], agree_classes),
        "",
        "### Threshold sweep with the LLM",
        "",
        "Accepted = the model alone (as above), or the LLM asked and agreeing with the model on a class "
        f"recorded for this model as safe on agreement ({', '.join(agree_classes) or 'none recorded'}). "
        "Everything else is left for the human.",
        "",
        "| Threshold | Accepted, model alone | Accepted, LLM agrees | Left for the human | Coverage | Accepted (s) | Wrong (s) | Auto-accept error |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in llm["sweep"]:
        name = "none" if row["threshold"] == 0 else f"{row['threshold']:.2f}"
        lines.append(
            f"| {name} | {row['accepted_model_alone']} | {row['accepted_llm_agrees']} | {row['left_for_human']} "
            f"| {_pct(row['coverage'])} | {row['accepted_sec']} | {row['wrong_sec']} | {_pct(row['auto_accept_error'])} |"
        )
    return lines


async def ask_llm_about_all(client, llm, video_id: str, segments: list[dict]) -> list[dict]:
    """Get the LLM's answer for every segment (cached after the first time)."""
    one_frame_at_a_time = asyncio.Lock()

    async def get_frame(t_sec: float) -> bytes:
        async with one_frame_at_a_time:
            return await client.get_frame(video_id, t_sec)

    async def ask(segment: dict) -> dict:
        t_sec = frame_time(segment)
        return {**segment, **await llm.label_frame(video_id, t_sec, lambda: get_frame(t_sec))}

    results = await asyncio.gather(*(ask(s) for s in segments), return_exceptions=True)
    failures = [r for r in results if isinstance(r, BaseException)]
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(segments)} LLM answers are missing ({failures[0]}). "
            "The answers that did arrive are cached; run again to get the rest."
        )
    return results


async def evaluate(video_id: str, game_number: int, sample_fps: int | None = None, llm=None) -> dict:
    truth = load_truth(video_id, game_number)
    async with LabelerClient() as client:
        prediction = await client.predict_segments(video_id, game_number, sample_fps)
        for warning in prediction.get("warnings", []):
            print(f"  warning: {warning}")
        segments = [{**s, "model_label": s["class"]} for s in prediction["segments"]]
        if llm is not None:
            segments = await ask_llm_about_all(client, llm, video_id, segments)
    points = build_points(truth, segments, prediction["start_sec"], prediction["end_sec"])
    rule = config.accept_rule(prediction.get("scene_model_sha256"))
    with_llm = {"llm": llm_report(points, segments, llm.model, llm.prompt_id, rule)} if llm is not None else {}
    return {
        **with_llm,
        "video_id": video_id,
        "game_number": game_number,
        "sample_fps": prediction["sample_fps"],
        "role": prediction.get("role", label_files.TRAINING),
        "scene_model_sha256": prediction.get("scene_model_sha256"),
        "segments": len(segments),
        "labelled_sec": round(len(points) * GRID_SEC, 1),
        "model_accuracy": accuracy(points),
        "away_from_edges": accuracy_away_from_edges(points, truth),
        "sampled": sampled_frame_accuracy(truth, prediction, segments),
        "segmentation_ceiling": segmentation_ceiling(points),
        "per_class": per_class(points),
        "sweep": sweep(points, segments, SWEEP_THRESHOLDS, rule.never_alone),
        "accept_rule": {
            "threshold": rule.threshold,
            "never_alone": sorted(rule.never_alone),
            "agree_classes": sorted(rule.agree_classes),
        },
    }


def parse_game(text: str) -> tuple[str, int]:
    """ "VIDEO_ID:GAME" -> (video id, game number)."""
    video, _, number = text.rpartition(":")
    if not video or not number.isdigit():
        raise ValueError(f"{text!r} is not VIDEO_ID:GAME, for example XUkRx6CpL04:3")
    return video, int(number)


def _kind(llm) -> str:
    return f"llm_{llm.model}_{llm.prompt_id}" if llm is not None else "model_only"


async def run_report(video_id: str, game_number: int, fps: int | None, llm) -> dict:
    """Evaluate one game, write its report under output/eval/, and return it."""
    report = await evaluate(video_id, game_number, fps, llm)
    report["scene_model"] = config.MODEL_NAME
    out_dir = config.OUTPUT_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    # The prompt id is in the file name, so a run with changed definitions writes a new
    # report beside the old one and never replaces it.
    # So is the scene model's name, so measuring a new model keeps the old model's reports.
    stem = f"{video_id}_g{game_number}_{report['sample_fps']}fps_{config.MODEL_NAME}_{_kind(llm)}"
    markdown = to_markdown(report)
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2))
    (out_dir / f"{stem}.md").write_text(markdown)
    print(markdown)
    print(f"Saved to {out_dir / stem}.json and .md")
    return report


async def run_pair(chosen_on: tuple[str, int], checked_on: tuple[str, int], fps: int | None, llm) -> dict:
    """Choose the threshold on one game and check it on another. Both must be games the model may be scored on."""
    if chosen_on == checked_on:
        raise ValueError("the threshold must be checked on a different game from the one it is chosen on")
    for video_id, game_number in (chosen_on, checked_on):  # both checked before any work or LLM call
        check_may_score(video_id, game_number)
    reports = [await run_report(*game, fps, llm) for game in (chosen_on, checked_on)]
    pair = pair_report(reports[0], reports[1], config.MAX_AUTO_ACCEPT_ERROR)
    out_dir = config.OUTPUT_DIR / "eval"
    stem = (
        f"threshold_{chosen_on[0]}_g{chosen_on[1]}_to_{checked_on[0]}_g{checked_on[1]}_"
        f"{reports[0]['sample_fps']}fps_{config.MODEL_NAME}_{_kind(llm)}"
    )
    markdown = pair_markdown(pair)
    (out_dir / f"{stem}.json").write_text(json.dumps(pair, indent=2))
    (out_dir / f"{stem}.md").write_text(markdown)
    print(markdown)
    print(f"Saved to {out_dir / stem}.json and .md")
    return pair


def main() -> int:
    parser = argparse.ArgumentParser(description="Score the pipeline against the human labels for an unseen game.")
    parser.add_argument("--video", default=config.DEFAULT_VIDEO_ID)
    parser.add_argument("--game", type=int, help="score this one game of --video")
    parser.add_argument("--choose-on", metavar="VIDEO:GAME", help="choose the threshold on this game...")
    parser.add_argument("--check-on", metavar="VIDEO:GAME", help="...and report what it gives on this one")
    parser.add_argument("--fps", type=int, default=None, help="frames sampled per second (default: the project setting)")
    parser.add_argument("--llm", action="store_true", help="also ask the LLM about every segment and score it")
    parser.add_argument("--llm-model", default=None, help="LLM model id (default: the project setting)")
    args = parser.parse_args()
    pair = bool(args.choose_on or args.check_on)
    if pair and not (args.choose_on and args.check_on):
        parser.error("--choose-on and --check-on go together")
    if pair == (args.game is not None):
        parser.error("give either --game, or --choose-on with --check-on")

    if not re.fullmatch(r"[A-Za-z0-9._-]+", config.MODEL_NAME):  # checked before any work or LLM call
        raise ValueError(f"model folder name {config.MODEL_NAME!r} cannot be used in a file name")
    try:
        games = [parse_game(args.choose_on), parse_game(args.check_on)] if pair else [(args.video, args.game)]
    except ValueError as error:
        parser.error(str(error))
    if pair and games[0] == games[1]:
        parser.error("the threshold must be checked on a different game from the one it is chosen on")
    if pair and args.video != config.DEFAULT_VIDEO_ID:
        parser.error("--video goes with --game; --choose-on and --check-on name their own videos")
    for video_id, game_number in games:  # refuse a game that must not be scored before an LLM is set up
        check_may_score(video_id, game_number)
    llm = None
    if args.llm or args.llm_model:
        from labeler.llm import GeminiLabeler
        llm = GeminiLabeler(model=args.llm_model)
    if pair:
        asyncio.run(run_pair(games[0], games[1], args.fps, llm))
    else:
        asyncio.run(run_report(args.video, args.game, args.fps, llm))
    if llm is not None:
        print(f"LLM ({llm.model}): {llm.calls_made} new calls ({llm.tokens_in} tokens in, {llm.tokens_out} out), the rest from the cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
