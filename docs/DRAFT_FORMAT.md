# The draft label file

What this pipeline writes, how RunItBack's labelling GUI reads and edits it,
and what the GUI still lacks for reviewing a draft.

## Where it goes

`output/<video_id>_g<game_number>_draft.json`, for example
`output/XUkRx6CpL04_g3_draft.json`. Only the MCP tool `save_draft_labels`
writes it, and only inside `output/`. Nothing here ever writes to RunItBack's
`data/scene_classifier/raw_labels/`.

## Format

The same structure as RunItBack's hand-label files, with extra fields on each
segment:

```json
{
  "video_id": "XUkRx6CpL04",
  "video_path": ".video_cache/XUkRx6CpL04.mp4",
  "games": [
    {
      "game_number": 3,
      "stage": "final_destination",
      "start_sec": 437.12,
      "end_sec": 646.4,
      "labels": [
        {"start_sec": 437.12, "end_sec": 465.5, "class": "non_gameplay",
         "source": "model", "model_label": "non_gameplay",
         "mean_confidence": 0.93, "min_confidence": 0.91},

        {"start_sec": 512.0, "end_sec": 513.5, "class": "one_offstage",
         "source": "human", "model_label": "one_on_ledge",
         "mean_confidence": 0.47, "min_confidence": 0.41,
         "llm_label": "one_offstage",
         "llm_reason": "One player is below the stage edge, not holding the ledge"},

        {"start_sec": 530.0, "end_sec": 530.5, "class": "both_airborne",
         "source": "llm", "needs_review": true, "model_label": "one_airborne",
         "mean_confidence": 0.38, "min_confidence": 0.38,
         "llm_label": "both_airborne", "llm_reason": "Both players are off the ground"}
      ]
    }
  ]
}
```

(The values above are made up to show the shape.)

### Fields the GUI needs

| Field | Meaning |
|---|---|
| `start_sec`, `end_sec` | The segment's time range, in seconds from the start of the video |
| `class` | One of the 14 scene classes (`CLASSES.md` points to the definitions) |

### Fields this pipeline adds

| Field | Meaning |
|---|---|
| `source` | Who decided `class`: `model` (alone, agreeing with the first LLM on a class recorded as safe for that model, or a deferred segment left with the model's label), `llm` (a deferred segment given the LLM's label) or `human`. Always present |
| `needs_review` | `true` if the segment was bound for the human but the question cap was reached, or the person skipped the question. Absent otherwise |
| `model_label` | The small model's label |
| `mean_confidence`, `min_confidence` | The model's average and lowest confidence over the segment's frames |
| `llm_label`, `llm_reason` | The first LLM's class and its one-line reason. Present only if it was asked |

`stage`, and the game's `start_sec` and `end_sec`, are copied from the
ground-truth file's entry for that game. So are the other fields that describe
the game itself, if that entry has them: the per-game fields of RunItBack's
schema (`runitback_shared/schema.json`, `group_fields`), which since
2026-12-03 are `stage`, `character_p1` and `character_p2`. Nothing else is
copied from that entry or its file: not the labels, not `labelled_by`, `mode`
or `status` (the draft's labels were not made that way), and not any other
field, including detection fields such as `go_sec` and fields this code does
not know. A draft is a new file, not a save of the hand-label file, so this
is a deliberate exception to the format's rule that every tool keeps unknown
fields. If no hand-label file has the game, everything comes from the video's
label skeleton (see "A draft made from a skeleton" below).

This pipeline never works out a stage or a character. A draft of a new video
says stage `unknown` and has no characters unless its skeleton has them.

Each game also carries `produced_by`, which records what made the draft:

| Field | Meaning |
|---|---|
| `scene_model` | The name of the scene model's folder |
| `scene_model_sha256` | The SHA-256 hash of `scene_classifier.onnx`, so two models are told apart even if a folder name is reused |
| `llm_model`, `llm_prompt_id` | The first LLM and the id of the prompt it was given, or `null` if no LLM was used |

The MCP server fills in the scene model itself, from the model file in its
model folder; the caller cannot set it.

A draft of a game from a *gold* video also carries `"role": "gold"` at the top
of the file. A gold video is test data only, so its draft exists to be scored
against the hand labels, never to be reviewed and trained on. RunItBack's
training refuses any file marked gold, so the mark protects the draft even if
it is copied into a label folder by mistake.

## A draft made from a skeleton

A *label skeleton* is a file RunItBack writes for a video before anyone labels
it (`data/scene_classifier/skeletons/<video_id>.json`, made by its
`tools/make_label_skeleton.py`). It has the label-file format with empty
`labels`: the games its detection found, with proposed start and end times.

The pipeline uses a skeleton only for a game that no hand-label file has. The
draft then also carries:

| Where | Field | Meaning |
|---|---|---|
| Game | `status` | `draft`. The skeleton says `skeleton`; only RunItBack's labelling tool sets `labelled` |
| Game | `bounds_confirmed` | `true` only if the skeleton says `true` (set there by the labelling tool) and this pipeline did not move an edge. Otherwise `false` |
| Game | `ends_with_game_screen`, `go_sec`, `game_sec`, `start_source`, `end_source` | Copied from the skeleton: what the detection saw |
| Game | `bounds_cut_to_hand_labels` | `true` if the skeleton's game ran into a game the hand-label file has, and was cut back to that game's edge. Absent otherwise. Added by this pipeline |
| File | `format`, `role`, `fps`, `duration_sec`, `resolution`, `detection` | Copied from the skeleton. `detection.warnings` are also printed at the end of a run |

Any other field the skeleton has, on the game or the file, is copied too.
Only the drafted game is written, as in every draft.

A warning that RunItBack's video list may be out of date is returned by the
tools and printed at the end of a run. It is never written into the draft.

Refused, in code (`resolve_game` in `labeler/label_files.py`):

- a training video that RunItBack's video list marks `benchmark` or `gold`, or
  gives a reason this code does not know, and any training video while that list
  cannot be read. This applies to every draft,
  not only one made from a skeleton (PLAN.md decision 24)
- a video whose skeleton and hand-label file give different roles
- a gold video's game that is only in the skeleton (a gold game is labelled by hand first)
- a skeleton game that lies wholly inside a game the hand-label file has, or has one wholly inside it
- a skeleton game that already has labels, or whose `status` is not `skeleton`
- a skeleton that names another video, has a format other than 1, or has no role

For a video with no hand-label file, the skeleton's `role` is the only thing
that says whether the video is gold, and a person types it when making the
skeleton. The code cannot check it.

Checked on 2026-11-30 against the three skeletons RunItBack had made:
`XUkRx6CpL04` (all three games) and `QgVHJs1CWU0` game 1 took the hand-label
bounds, `QgVHJs1CWU0` games 2 and 3 were refused as unlabelled gold games, and
`g5T1i-l9rrY` was refused whole because its skeleton said `training` and its
hand labels are gold (RunItBack remade it as gold that day, after which it
behaved like `QgVHJs1CWU0`). Also checked by one model-only run on a temporary copy in which `XUkRx6CpL04` had a skeleton
and no label file. RunItBack's skeleton tool was in its pull request #24, not
merged yet. No draft of a new video has been made this way, and opening such a
draft in the GUI has not been tried.

## Checks before a draft is written

Done in code inside `save_draft_labels` (the rules are in `labeler/guardrails.py`; the two that need files are in `labeler/server.py`, and the video-list check is in `labeler/label_files.py`). If any check
fails, nothing is written and the error names the segment and the rule.

- every `class` is one of the 14
- every `source` is `model`, `llm` or `human`
- every segment ends after it starts and lies inside the game's bounds (0.05 s tolerance)
- segments are sorted and do not overlap
- a segment already saved with `source: human` cannot be changed or removed by a later save
- the file's path resolves to inside `output/`
- the LLM's name and prompt id, if given, are plain names (letters, digits, `.`, `_`, `-`)
- the scene model's file exists, so `produced_by` can be filled in
- for a gold video, the game's hand labels already cover it from start to end, with at most 2 s unlabelled (a gold game is labelled before any draft of it is made)
- for a training video, RunItBack's list of videos not to label can be read and does not mark the video `benchmark` or `gold`, or give it a reason this code does not know. This one stops the tool with an error before the other checks run

Every broken rule is listed in the result, not only the first. The file is
written to a temporary name and then renamed, so a crash cannot leave half a
file.

## Opening a draft in the GUI

```
cd ~/Projects/RunItBack
python tools/scene_labeler.py .video_cache/XUkRx6CpL04.mp4 \
    --labels ~/Projects/runitback-labeler/output/XUkRx6CpL04_g3_draft.json
```

The GUI uses `start_sec`, `end_sec` and `class` from each segment. It keeps
every other field, on the segment, the game and the file, and writes them back
on save (`tools/label_segments.py`). Ctrl+S saves to the path given by
`--labels`, so it saves over the draft, not over the ground truth.

## What the GUI does with a draft

Checked at RunItBack commit `eeb1175` on 2026-11-27, by reading
`tools/scene_labeler.py` and `tools/label_segments.py`. Correcting a real
draft in the GUI has not been tried from this repo.

A person can change a segment's class (`C`), cut it in two (`K`), move its
start or end (`[` / `]`), delete it, or label over a stretch (`S`, then a class
key). Labelling over labelled time replaces what was there, so segments never
overlap. Segments with `needs_review` are drawn hatched.

`source` says who decided a segment's class. The rule was agreed between the
two repos:

| Edit | `source` afterwards |
|---|---|
| A person creates a segment | `human` |
| A person changes its class | `human` |
| A person moves an edge | `human`, on both segments that meet at that edge |
| A piece left by a cut, or trimmed when a person labels over part of it | Unchanged. Nobody judged the piece, so it keeps all its draft fields |

A class change, an edge move or a cut never changes `needs_review`,
`model_label` or `llm_label`, so the model's and the LLM's proposals stay on a
segment corrected that way. Labelling over a whole segment is different: the
old segment is removed and the new one carries only `source: human`, so the
flag and both proposals go with it. A kept piece also keeps `mean_confidence`
and `min_confidence`, which were measured over the original, longer segment.

RunItBack's tool gained three classes after this check (`pre_game`,
`game_end`, `finishing_blow`). This pipeline has used the same 14 classes
since 2026-11-29.

A later pipeline run on the same game cannot undo this work: the save check
refuses to change or remove a `source: human` segment.

## What the GUI cannot do yet

1. **Mark a segment as reviewed.** `needs_review` stays on a segment after a
   person changes its class or moves its edge.
2. **Jump to the next segment that needs review.**
3. **Show the draft's other fields**: `source`, `model_label`, `llm_label`,
   `llm_reason`, the confidences and the game's `produced_by`.

These belong to a review screen in RunItBack's plan. Its plan says the
measurements on new videos decide whether the screen is built. It is to show
`min_confidence` when it shows one confidence, and `produced_by`.

The finished file is copied into `raw_labels/` by the person, as a deliberate
step. Training reads only `start_sec`, `end_sec` and `class`, so the extra
fields do no harm there.

**The stage and both characters must be set first.** Since 2026-12-03
RunItBack's import (`tools/import_labels.py`) refuses a game with labels whose
`stage`, `character_p1` or `character_p2` is missing or `unknown`, and a test
there fails if such a game is in its label folders. A draft of a new video has
none of the three set unless its skeleton has them, so the person sets them in the labelling tool during
review (the schema gives the keys `T`, `Q` and `W`). Checked at RunItBack
commit `e42a84a` by reading the import's code and the schema; importing a
draft has not been tried from this repo.
