"""Label format 1: this repo's reading and writing of label files, against RunItBack's shared cases.

RunItBack fixes the format as data files, and each tool that reads or writes
label files runs them with a runner of its own. The cases here are a copy made
by scripts/sync_from_runitback.py (runitback_shared/cases); RunItBack's
label_format/README.md says how a runner works.

What is run:
- cases/roundtrip: each file is read with this repo's label-file reader
  (labeler/label_files.py) and written with its only writer (the server's
  _write_json), then compared with what the case expects.
- For a case whose segments all carry `source`, the segments are also offered
  to save_draft_labels. That tool is not a load-and-save: it refuses a segment
  field it does not know. The check is that segments come back from the draft
  exactly as given, or nothing is written; never a field dropped quietly.

What is not run:
- cases/edits. Nothing in this repo labels a span, cuts, deletes or moves an
  edge of a segment; RunItBack's labelling tool does that. The cases are
  copied all the same, so that an edit added here later has them.
- cases/import. Those are the checks RunItBack applies when it imports a
  label file. They are RunItBack's to run.

The same copy holds RunItBack's class definitions and class schema; the last
tests here check this repo's class list and prompt against them.
"""

import hashlib
import json
from pathlib import Path

import pytest

from labeler import classes, config, guardrails, label_files, llm, server

SHARED = config.RUNITBACK_SHARED_DIR
CASES = SHARED / "cases"
TOLERANCE = 1e-6


def _cases(folder: str):
    paths = sorted((CASES / folder).glob("*.json"))
    assert paths, f"no cases in {CASES / folder}"
    return [pytest.param(json.loads(p.read_text()), id=p.stem) for p in paths]


def same(a, b) -> bool:
    """Structural equality: key order ignored, numbers equal within TOLERANCE."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= TOLERANCE
    return a == b


@pytest.fixture
def folders(tmp_path, monkeypatch):
    for name, setting in (("raw_labels", "GROUND_TRUTH_DIR"), ("gold_labels", "GOLD_LABELS_DIR"),
                          ("skeletons", "SKELETONS_DIR"), ("output", "OUTPUT_DIR")):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(config, setting, tmp_path / name)
    model_dir = tmp_path / "test_model"
    model_dir.mkdir()
    (model_dir / "scene_classifier.onnx").write_bytes(b"stands in for a model file")
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(server, "_video_path", lambda video_id: None)  # no video is opened in these tests
    return tmp_path


def _put(case_file: dict) -> str:
    """Write a case's file where this repo looks for a hand-label file. Returns its video id."""
    folder = config.GOLD_LABELS_DIR if case_file.get("role") == label_files.GOLD else config.GROUND_TRUTH_DIR
    (folder / f"{case_file['video_id']}.json").write_text(json.dumps(case_file))
    return case_file["video_id"]


@pytest.mark.parametrize("case", _cases("roundtrip"))
def test_roundtrip_case(case, folders):
    data, _role = label_files.load(_put(case["file"]))
    saved_file = folders / "saved.json"
    server._write_json(saved_file, data)
    saved = json.loads(saved_file.read_text())
    expected = case.get("saved", case["file"])
    assert same(saved, expected), f"{case['rule']}\n got:      {saved}\n expected: {expected}"


def _games_with_a_source_on_every_segment(case_file: dict) -> list[dict]:
    """A draft needs `source` on every segment, so only such games can be offered to save_draft_labels."""
    return [g for g in case_file["games"] if g["labels"] and all("source" in label for label in g["labels"])]


def _fields_the_draft_writer_does_not_know(game: dict) -> set[str]:
    known = set(guardrails.REQUIRED_FIELDS) | set(guardrails.OPTIONAL_FIELDS)
    return {field for label in game["labels"] for field in label} - known


@pytest.mark.parametrize("case", _cases("roundtrip"))
def test_a_draft_holds_its_segments_exactly_as_given_or_is_refused_whole(case, folders):
    """save_draft_labels is not a load-and-save: it takes segments from the workflow, and by design it
    refuses a field it does not know (the workflow cannot invent fields). It must never drop a field
    quietly or change a number. So: either the segments come back exactly, or nothing is written."""
    video_id = _put(case["file"])
    for game in _games_with_a_source_on_every_segment(case["file"]):
        result = server.save_draft_labels(video_id, game["game_number"], json.loads(json.dumps(game["labels"])))
        unknown = _fields_the_draft_writer_does_not_know(game)
        if unknown:
            assert result["saved"] is False and all(any(f in e for e in result["errors"]) for f in unknown), result
            assert list(config.OUTPUT_DIR.iterdir()) == []
            continue
        assert result["saved"] is True, result
        draft = json.loads(Path(result["path"]).read_text())
        assert same(draft["games"][0]["labels"], game["labels"]), case["rule"]
        assert (draft["games"][0]["start_sec"], draft["games"][0]["end_sec"]) == (game["start_sec"], game["end_sec"])


def test_the_draft_writer_check_is_not_empty():
    games = [g for case in _cases("roundtrip") for g in _games_with_a_source_on_every_segment(case.values[0]["file"])]
    assert any(not _fields_the_draft_writer_does_not_know(g) for g in games)  # some are written and compared
    assert any(_fields_the_draft_writer_does_not_know(g) for g in games)  # and the refusal is exercised


def test_the_copied_files_are_exactly_what_the_sync_script_wrote():
    source = json.loads((SHARED / "SOURCE.json").read_text())
    on_disk = {p.relative_to(SHARED).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in SHARED.rglob("*") if p.is_file() and p.name != "SOURCE.json"}
    assert on_disk == source["sha256"], "runitback_shared/ was changed by hand; run scripts/sync_from_runitback.py"
    assert len(source["runitback_commit"]) == 40


def test_the_class_list_is_the_schemas_in_the_same_order():
    schema = json.loads((SHARED / "schema.json").read_text())
    assert list(classes.CLASSES) == [c["id"] for c in schema["classes"]]


def test_the_prompt_is_built_from_the_copied_definitions():
    definitions = config.SCENE_CLASSES_FILE.read_text()
    prompt = llm.build_prompt()
    for heading in llm.PROMPT_SECTIONS:
        assert llm._section(definitions, heading) in prompt
    # Every class is defined in the text the LLM is given.
    for name in classes.CLASSES:
        assert name in prompt, name
