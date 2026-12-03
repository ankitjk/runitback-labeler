"""Settings for the whole pipeline. Change behaviour here, not in the code."""

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# RunItBack is read-only from this repo.
RUNITBACK_ROOT = Path(os.environ.get("RUNITBACK_ROOT", "~/Projects/RunItBack")).expanduser()
VIDEO_CACHE_DIR = RUNITBACK_ROOT / ".video_cache"
GROUND_TRUTH_DIR = RUNITBACK_ROOT / "data" / "scene_classifier" / "raw_labels"  # training videos' hand labels
GOLD_LABELS_DIR = RUNITBACK_ROOT / "data" / "scene_classifier" / "gold_labels"  # gold (test-only) videos' hand labels
# Label skeletons: a video's games found by RunItBack's detection, with no labels
# (tools/make_label_skeleton.py there). They give game bounds for a game no hand-label file has.
SKELETONS_DIR = RUNITBACK_ROOT / "data" / "scene_classifier" / "skeletons"
SKELETON_FORMAT = 1
# RunItBack's list of videos that must not be labelled as training data (its
# label_format/README.md, "Videos not to label"). Read from the RunItBack folder
# each time, not copied: it changes whenever a video is labelled or measured on.
VIDEO_LIST_FILE = RUNITBACK_ROOT / "label_format" / "schemas" / "runitback" / "videos.json"
VIDEO_LIST_FORMAT = 1
# What the list in the folder is compared with, to warn when the folder is out
# of date: the folder's own record of GitHub's main, as of its last fetch.
RUNITBACK_MAIN_REF = "origin/main"

# RunItBack's files that this repo needs a copy of: the class definitions (the
# LLM's prompt is built from them), the class schema, and the label format's
# rules and cases. Written only by scripts/sync_from_runitback.py; never edited here.
RUNITBACK_SHARED_DIR = REPO_ROOT / "runitback_shared"
SCENE_CLASSES_FILE = RUNITBACK_SHARED_DIR / "SCENE_CLASSES.md"
SCHEMA_FILE = RUNITBACK_SHARED_DIR / "schema.json"  # the classes and the per-game fields (stage, characters)

# The scene model's folder: scene_classifier.onnx and class_mapping.json. Set
# LABELER_MODEL_DIR to use another model, for example a run folder written by RunItBack.
MODEL_DIR = Path(os.environ.get("LABELER_MODEL_DIR") or REPO_ROOT / "models" / "heldout_g3").expanduser().resolve()
MODEL_NAME = MODEL_DIR.name  # goes into report file names
OUTPUT_DIR = Path(os.environ.get("LABELER_OUTPUT_DIR", REPO_ROOT / "output")).expanduser()

DEFAULT_VIDEO_ID = "XUkRx6CpL04"

# Models are known by the SHA-256 of scene_classifier.onnx, never by folder name.
HELDOUT_G3_SHA256 = "e55632bd4f704d578b13e7f171c2a47563cd47adba10f42a1e7e28a7a31d9e96"
# RunItBack's run 2026-11-29_14class-g3-midval-sqrt. Its training games come from its run.json.
G3_MIDVAL_SHA256 = "378f83997b68b370f3122e46288396be443dd49337f0e91968913d5285fcbc9f"

# The games a model never trained on. The evaluation refuses any other game,
# because scores on training games are not real scores. This table is checked
# first. Only a model that is not in it is looked up in the run record that
# RunItBack writes beside a model (run.json). A model in neither has no unseen games.
UNSEEN_GAMES_BY_MODEL = {HELDOUT_G3_SHA256: frozenset({("XUkRx6CpL04", 3)})}

# The games a model trained on (training and validation). A model may be scored
# on a gold video only if none of that video's games is here. Checked the same
# way: this table first, then split.train_games in run.json. A model in neither
# has no record of its training, so it is scored on no gold game.
TRAINED_GAMES_BY_MODEL = {HELDOUT_G3_SHA256: frozenset({("XUkRx6CpL04", 1), ("XUkRx6CpL04", 2)})}

SAMPLE_FPS = 2

# The rule for choosing a threshold: the lowest one in the sweep whose accepted
# time is under this share wrong. `evaluate --choose-on A --check-on B` applies
# it to game A and reports what it gives on game B.
MAX_AUTO_ACCEPT_ERROR = 0.10
# A class needs this much agreed time on a game before its agreement error counts as measured.
MIN_AGREED_SEC = 2.0



@dataclass(frozen=True)
class AcceptRule:
    """What may be accepted without a person, for one scene model. The default accepts nothing."""

    # Accept a segment on the model's word alone at or above this confidence. None: never.
    threshold: float | None = None
    # Classes never accepted on the model's word alone, whatever its confidence.
    never_alone: frozenset[str] = frozenset()
    # Classes accepted when the model and the LLM give the same class. Agreement
    # on any other class goes to the person.
    agree_classes: frozenset[str] = frozenset()


# A rule holds only for the model it was measured on, so rules are recorded by
# the model file's hash. A model that is not listed accepts nothing. The numbers
# come from `evaluate --choose-on A --check-on B --llm`; a person writes them here.
#
# 2026-11-29_14class-g3-midval-sqrt, measured 2026-11-30 on game 1 of two gold videos:
# - No threshold has under 10% of accepted time wrong on either game.
# - Agreement on non_gameplay and respawning, chosen on g5T1i-l9rrY and checked on
#   QgVHJs1CWU0: 9.2% of game time accepted, 1.9% of it wrong. pre_game and
#   one_on_ledge qualified only the other way round, from 3.5 s and 3.0 s, and are left out.
#
# heldout_g3 is not listed. Its threshold of 0.40 (chosen and measured on game 3,
# 5.4% wrong) was removed on 2026-11-30: against game 3 as relabelled on
# 2026-11-29 it is 11.8% wrong, over the 10% rule. Both figures were measured with
# respawning and one_on_ledge never accepted alone, the fixed rule of the time.
ACCEPT_RULE_BY_MODEL = {
    G3_MIDVAL_SHA256: AcceptRule(agree_classes=frozenset({"non_gameplay", "respawning"})),
}


def accept_rule(scene_model_sha256: str | None) -> AcceptRule:
    return ACCEPT_RULE_BY_MODEL.get(scene_model_sha256, AcceptRule())

# The first-opinion LLM. The key is read from this environment variable and nowhere else.
# Measured on game 3 (2026-11-24): gemini-4-hydrogen's labels match the human for
# 69.2% of game time, gemini-3.5-flash-lite's for 50.5%. Hydrogen needs a paid
# Google tier: the free tier gave it 20 requests a day, and one game needs about
# 200. gemini-3.5-flash-lite ran a whole game on the free tier (--llm-model).
LLM_MODEL = "gemini-4-hydrogen"
LLM_API_KEY_ENV = "GEMINI_API_KEY"
LLM_CONCURRENCY = 4  # calls in flight at once

MAX_QUESTIONS = 10

# A gold game counts as hand-labelled only when its labels cover the game from
# start to end, with at most this much time left unlabelled. The three
# hand-labelled games of XUkRx6CpL04 leave 0.1, 1.0 and 0.1 s (small gaps
# between segments), so 2 s allows that and refuses a game saved part-way.
GOLD_MAX_UNLABELLED_SEC = 2.0

# The ground truth's own first game-3 label starts 0.017 s before the game does.
BOUNDS_TOLERANCE_SEC = 0.05

# Which label a segment gets when it was bound for the human but the question
# cap was reached: "model" or "llm". Measured on game 3 with gemini-4-hydrogen:
# where the two disagreed (120.0 s) the LLM matched the human for 78.1 s and the
# model for 6.1 s, so the LLM's label is used when it gave one.
DEFERRED_LABEL = "llm"
