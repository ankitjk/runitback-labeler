# runitback-labeler

An agentic pre-labelling pipeline for RunItBack's scene classifier. It proposes
scene labels for Super Smash Bros. Ultimate gameplay, routes uncertain or
disputed segments to a human, and writes a draft label file that the human
finishes in RunItBack's existing labelling tool.

Built with LangGraph (the workflow) and an MCP server (the only access to data).

| Read this | For |
|-----------|-----|
| `PLAN.md` | Settled decisions, module layout, known limits, what is not built |
| `runitback_shared/SCENE_CLASSES.md` | Class definitions and the ranking (an exact copy of RunItBack's; `CLASSES.md` has this repo's notes on them) |
| `runitback_shared/LABEL_FORMAT.md` | The label file format and its rules (an exact copy of RunItBack's `label_format/README.md`) |
| `docs/DRAFT_FORMAT.md` | The draft file's fields, and what the labelling GUI can and cannot do with it |
| `docs/CONCEPTS.md` | LangGraph, MCP and evaluation terms in plain words |

Run the `rules-reviewer` agent after finishing a piece of work and before any commit.

## Workflow for every change

Adopted 2026-11-30. RunItBack has the same commit hook and tests workflow.

1. **A significant change goes through a pull request.** Work on a branch,
   push the branch, open a pull request into `main`. Significant means
   anything that changes what the code does, what a guardrail allows, or a
   number or claim in the docs. Since 2026-11-30 GitHub refuses any direct
   push to `main`, so a typo needs a pull request too. The owner merges.
2. **The tests run on every pull request** and on every push to `main`
   (`.github/workflows/tests.yml`): the key scan, then `uv run pytest`. They
   need no video, model file, API key or RunItBack checkout, so a test must
   make its own files in a temporary folder. Do not merge while they fail.
3. **A key scan runs before every commit** (`scripts/hooks/pre-commit`, which
   runs `scripts/check_secrets.py --staged`). It refuses a commit that adds
   something shaped like an API key, or a file this repo never commits
   (`output/`, `models/`, video and model files, `.env`, `CLAUDE.local.md`), even when
   `git add -f` got it past `.gitignore`. Turn it on once per clone:
   `git config core.hooksPath scripts/hooks`. It knows the common key formats
   only, so the Secrets rule below still stands. Use `git commit --no-verify`
   only for a confirmed false alarm.

`main` is protected on GitHub (set 2026-11-30): a pull request is required,
the `tests` check must pass, the rules apply to administrators, and force
pushes and deleting the branch are blocked. No approving review is required,
because a sole owner cannot approve their own pull request.

## Why it exists

RunItBack's bottleneck is labelled data. Its training data is one video
(`XUkRx6CpL04`, 3 games). Game 1 of two more videos (`g5T1i-l9rrY`,
`QgVHJs1CWU0`) is hand-labelled as gold: test data only. On those two gold
games the six 14-class scene models built so far score 40.7% to 54.9% on
their own (measured 2026-11-30; README and PLAN.md). An earlier 92% came
from a random frame split that leaked near-duplicate frames 0.5 s apart, so
it is not a real score. More labelled videos are the fix, and hand labelling
is slow.

## Relationship to RunItBack

RunItBack lives at `~/Projects/RunItBack`. This repo talks to it **through
files only**, never by importing its code:

| What | Path |
|------|------|
| Human labels, training videos | `~/Projects/RunItBack/data/scene_classifier/raw_labels/<video_id>.json` |
| Human labels, gold (test-only) videos | `~/Projects/RunItBack/data/scene_classifier/gold_labels/<video_id>.json`, marked `"role": "gold"` |
| Label skeletons (detected game bounds, no labels; read-only) | `~/Projects/RunItBack/data/scene_classifier/skeletons/<video_id>.json` |
| Videos not to label as training data (read each time, not copied; read-only; compared with the folder's `origin/main` by read-only git commands, no fetch) | `~/Projects/RunItBack/label_format/schemas/runitback/videos.json` |
| The label format's rules and cases, the class definitions and the class schema (RunItBack's; copied here by `scripts/sync_from_runitback.py` with a hash per file, never edited here) | `~/Projects/RunItBack/label_format/`, `docs/SCENE_CLASSES.md` -> `runitback_shared/` |
| Video | `~/Projects/RunItBack/.video_cache/XUkRx6CpL04.mp4` (~470 MB) |
| Labelling GUI | `~/Projects/RunItBack/tools/scene_labeler.py` - opens a draft with `--labels <file>` |
| Model used here | `models/heldout_g3/scene_classifier.onnx` + `class_mapping.json` (this repo, gitignored) |

Do not modify RunItBack from this repo. Its ground-truth label files are read-only here.

## Label format (must match exactly - the GUI loads it)

The format is RunItBack's: label format 1, written down in its
`label_format/README.md` (copied to `runitback_shared/LABEL_FORMAT.md`), with
cases every tool must pass (`runitback_shared/cases/`; this repo's runner is
`tests/test_label_format.py`). Read that file; don't restate the format here.
What this pipeline adds to a draft is in `docs/DRAFT_FORMAT.md`.

Labels are **time segments**, not frames. Human segments are short, mostly
0.2-0.6 s. Game bounds in the ground-truth file: game 1 0.0-204.0 s
(smashville), game 2 204.0-437.1 s (battlefield), game 3 437.1-646.4 s
(final_destination).

Facts checked on 2026-11-24:

- The video is 1920x1080 at 60 frames per second, 38,785 frames.
- Game 3's first human label starts at 437.1 s, just before the game's
  `start_sec` (437.1167). Bounds checks need a small tolerance (0.05 s).
- The human labels have small gaps and overlaps: game 3 has a 0.1 s gap at
  493.4-493.5 s; game 1 had a 0.1 s overlap at 84.5-84.6 s (fixed in RunItBack
  since, commit `5a5a51f`).
- (Checked 2026-11-27 at RunItBack commit `eeb1175`.) The labelling GUI can
  correct a draft: it changes, cuts, deletes and relabels loaded segments,
  keeps the extra fields on save, and marks a segment a person decides as
  `source: human`. It has no way to mark a segment as reviewed and no review
  screen yet. Details in `docs/DRAFT_FORMAT.md`.

## The 14 scene classes

`non_gameplay, both_grounded, one_airborne, both_airborne, one_offstage,
both_offstage, one_on_ledge, both_on_ledge, one_knocked_down,
both_knocked_down, respawning, pre_game, game_end, finishing_blow`

The last three were added on 2026-11-29 (RunItBack added them on 2026-11-26).
They describe the whole screen and are checked before the player states.

**Definitions and tie-break ranking: `runitback_shared/SCENE_CLASSES.md`**, an
exact copy of RunItBack's. The LLM prompt is built from it. Don't paraphrase
it from memory and never edit the copy: change RunItBack's file, then run
`scripts/sync_from_runitback.py`.

The model knows only the classes that had enough training frames. **Always
read its output order from `class_mapping.json`** (`{"0": "both_airborne", ...}`).
Never hardcode it: RunItBack had a bug (ISSUE-017, fixed 2026-11-27) from doing exactly that.

## Model inference (match RunItBack exactly)

From `~/Projects/RunItBack/runitback/cv/scene_classifier.py:207-220`, per frame
(OpenCV BGR):

1. `cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)`
2. BGR -> RGB
3. `/ 255.0`, then ImageNet normalise: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
4. HWC -> NCHW float32, run with onnxruntime, softmax the output for confidence

Copy these lines. Don't import RunItBack.

## The model in `models/heldout_g3/`

Trained on games 1-2 of `XUkRx6CpL04` only (trained 2026-11-24, best epoch 10).
**Game 3 was never seen**, so game 3 is the honest evaluation set for this whole
pipeline. Never evaluate on games 1 or 2 with this model: it trained on them.

It outputs **8 classes**, in this order (also in `class_mapping.json`):
`both_airborne, both_grounded, both_offstage, non_gameplay, one_airborne,
one_offstage, one_on_ledge, respawning`. It **cannot** predict `both_on_ledge`,
`one_knocked_down` or `both_knocked_down` (too few training frames), so those
can only come from the LLM or the human.

Measured on game 3 (490 frames, `test_metrics.json`): **39.2% accuracy**, 44.9%
macro recall.

| Class | True frames | Predicted | Recall | Precision |
|---|---|---|---|---|
| both_airborne | 45 | 3 | 4.4% | 66.7% |
| both_grounded | 49 | 32 | 46.9% | 71.9% |
| both_offstage | 82 | 44 | 41.5% | 77.3% |
| non_gameplay | 84 | 118 | 78.6% | 55.9% |
| one_airborne | 101 | 35 | 17.8% | 51.4% |
| one_offstage | 91 | 52 | 19.8% | 34.6% |
| one_on_ledge | 14 | 79 | 50.0% | 8.9% |
| respawning | 24 | 127 | 100% | 18.9% |

These 490 frames were taken from inside each labelled segment, at least 0.15 s
from its edges (`tools/extract_labeled_frames.py` in RunItBack). This
pipeline's own evaluation covers all game time, including scene changes, so
its model-only accuracy is a different number. Say which is which.

It badly over-predicts the rare classes `respawning` and `one_on_ledge` (5x
their true count), an effect of inverse-frequency class weights. So a
`respawning` or `one_on_ledge` prediction from this model should never be auto-accepted, and
confidence thresholds must be **measured** on game 3, not guessed. (Since
2026-11-30 what a model may accept is recorded per model in
`ACCEPT_RULE_BY_MODEL`; this model has no record, so nothing of its is
accepted without a person. PLAN.md decision 21.) The model
being weak is the point of the project: most segments will need a second
opinion or a human, and the evaluation shows how many.

`scene_classifier.onnx` takes input `input`, shape `(N, 3, 224, 224)` float32,
any batch size N, and outputs `output`, shape `(N, 8)` raw logits. It was
exported with PyTorch's older exporter (`dynamo=False`), because the default
exporter in torch 2.13 fixed the batch size at 1. It was checked against
PyTorch: max difference 2e-6 for batches of 1 and 5. `checkpoint_*.pt` files
are training checkpoints, not needed here.

## Environment

- Python 3.12 through `uv` (the system Python is 3.15). Run things with `uv run`.
- Pin `mcp>=1.30,<2`. Version 2.x renamed FastMCP to MCPServer, and
  `langchain-mcp-adapters` 0.3.1 fails to import with it.

## Rules

- **Guardrails live in code** (inside the MCP tools), never only in a prompt.
- **Never overwrite a human-labelled segment.** Drafts go to new files under
  `output/`, never over RunItBack's `raw_labels/`.
- **Every segment records where it came from** (`source`: `model`, `llm` or
  `human`). This is the minimal audit trail.
- **Secrets:** API keys come from environment variables only (macOS Keychain ->
  `~/.zprofile`). Never write a key into a file in this repo, including `.env`
  if it could be committed. A key committed by mistake stays in git history for good.
- **Never commit** videos, extracted frames, model files or `output/`. They are gitignored.
- **Gold videos are for testing only.** Never draft a gold game before it is
  fully hand-labelled, never score a model on a gold video if it trained on
  any game of that video (or on any game it trained on), and never treat a
  gold game's draft as training data. All three are checked in code (PLAN.md
  decision 19).
- **Benchmark videos are never drafted as training data.** A video that
  RunItBack's video list marks `benchmark` is refused when its role is
  training. So is one the list calls gold or gives a reason this code does not know, and
  no training video is drafted while the list cannot be read.
  Checked in code (PLAN.md decision 24).
- **Be honest about numbers.** Report measured results only, and say when
  something wasn't measured. This project will be shown publicly.
