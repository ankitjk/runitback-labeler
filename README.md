# runitback-labeler

A pipeline that drafts scene labels for Super Smash Bros. Ultimate gameplay
video, so a person corrects a draft instead of labelling from nothing. A small
vision model labels every frame, an LLM gives a second opinion where the model
can't be trusted, and a person is asked about the rest: where the two
disagree, or agree on a class where agreement has not been measured as safe. Every label in the draft records who decided it.

It is built with [LangGraph](https://langchain-ai.github.io/langgraph/) (the
workflow) and an [MCP](https://modelcontextprotocol.io/) server (the only
access to the video, the model and the label files).

**Status:** a working first demo, measured on one game of the training video
and one game each of two unseen videos. The numbers below are small-sample
results, not claims about other videos.

## The problem

[RunItBack](https://github.com/ankitjk/RunItBack), a separate project, classifies each moment of a match into
one of 14 scenes (`both_grounded`, `one_offstage`, `respawning` and so on;
definitions in [runitback_shared/SCENE_CLASSES.md](runitback_shared/SCENE_CLASSES.md)). Its bottleneck is labelled data:

- Only one video is labelled: 3 games, about 1,580 frames.
- On a game it has never seen, its scene model scores **48.3%** (measured in
  RunItBack, pooled over 3 leave-one-game-out folds).
- An earlier 92% came from a random frame split that put near-identical
  frames, 0.5 s apart, in both training and test. It was not a real score.

More labelled videos are the fix, and labelling by hand is slow: segments are
mostly 0.2 to 0.6 s long.

## How it works

```
MCP server (only door to data)        LangGraph workflow (typed state)

  predict_segments(video, game) <---  predict
  get_frame(video, t) -> JPEG   <--      |
  save_draft_labels(...)        <-    next_segment <----------------------+
     checks everything first             |                                |
                                         +- model is trusted -> accept ---+
                                         +- otherwise -------> llm_opinion|
                                         |                       +- agrees on a safe class -> accept
                                         |                       +- anything else -> human --+  (run pauses)
                                         |                       +- past the question cap -> defer
                                         +- no segments left -> save_draft -> END
```

One segment is handled per trip round the loop. With `--no-llm`, segments the
model is not trusted with go straight to `defer`. An LLM answer that fails
the checks takes the same path as a disagreement, and so does agreement on a
class that is not recorded as safe for the model.

| Actor | Job | Never does |
|---|---|---|
| Small model (ONNX; 8 classes in the default model, 10 in the newest) | Labels 2 frames per second, with a confidence. Neighbouring frames with the same label become one segment | Decide alone, unless a confidence threshold has been measured for that model. None has one today |
| LLM (Gemini) | Looks at a segment's middle frame and says what kind of screen it is and, for gameplay, what each player is doing, with a one-line reason | Pick the class, decide where a segment goes, touch files |
| Person | Settles what the model and LLM cannot, in the terminal: takes the model's label, the LLM's, or types another | - |
| Code | Turns the LLM's answer into a class with fixed rules (a whole-screen class first, then a ranking of the two player states), routes every segment, checks everything before a save | - |

The coordinator is fixed code, not an LLM. The LLM is called only where
judgement is needed, and it is asked one narrow question.

**What is accepted without a person is recorded for each scene model**, under
the hash of its model file, from measurements on videos it has not seen: a
confidence threshold for the model's word alone, classes never accepted that
way, and the classes on which "model and LLM agree" is accepted. A model with
no record has nothing accepted. For the newest model there is no threshold,
and agreement is accepted on `non_gameplay` and `respawning` only. Anything else
goes to the person, up to 10 questions a run. Past that, the segment is
written with `needs_review: true`.

## Guardrails are in code, not in prompts

An instruction in a prompt is a request the LLM may not follow. A check in
code always runs.

- **The server is the only door to the data.** The workflow cannot write a
  file; it can only ask `save_draft_labels`, which refuses the whole save and
  names the segment and the rule if anything is wrong: an unknown class, a
  missing or unknown `source`, a segment outside the game or overlapping
  another, or a path outside `output/`.
- **A person's answer is never overwritten.** A later save cannot change or
  drop a segment with `source: human`.
- **The LLM's answer is checked before use** (`check_answer` in
  [labeler/llm.py](labeler/llm.py)): it must be well-formed, the screen must
  be one of five and each player state one of six. An answer that fails has
  no class and goes to the person. The LLM cannot name a player-state class
  directly: those are worked out by code from the two states.
- **Every segment records who decided it**: `source` is `model`, `llm` or
  `human`, with the model's label, its confidence, and the LLM's label and
  reason kept beside the final label.
- **Test videos stay test videos.** A *gold* video is hand-labelled before
  any draft of it exists and is never trained on. The server refuses to draft
  a gold game until its hand labels cover the whole game, marks a gold game's draft as gold so
  that training refuses it, and the evaluation scores a model on a gold game
  only if the model's training record shows no game of that video.
- **Benchmark videos are never drafted as training data.** RunItBack lists
  the videos its detection is measured on. The server refuses to draft one as
  a training video, refuses a training video listed as gold or for a reason it does not know, and
  refuses every training video if it cannot read that list. A run warns when the list may be out of date.
- **Hand labels are read-only.** Drafts go to `output/`, never over the
  ground-truth files. The prediction tool takes only a game's start, end and
  stage from the hand-label file and never returns its labels.
- **Detected game times are never treated as confirmed.** For a video nobody
  has labelled, the game's start and end come from a *label skeleton*, a
  list of games that RunItBack's detection proposes. The hand-label file's
  times win for any game it has, a video marked gold is never drafted from
  detected times, and a draft made this way says its bounds are not confirmed
  unless a person confirmed them in RunItBack's tool and no edge was moved
  since. One gap: for a video with no hand-label file at all, the skeleton's
  own "training" or "gold" mark is all the code has, and a person types it.
- **The API key stays out of the repo and out of the server.** It is read from
  an environment variable by the workflow only; the server process is started
  without it. A scan before each commit, and again in the tests
  workflow, refuses anything shaped like an API key and any file the repo
  never commits (`scripts/check_secrets.py`; turn the commit hook on with
  `git config core.hooksPath scripts/hooks`).
- **The evaluation uses the graph's own routing functions**
  ([labeler/routing.py](labeler/routing.py)), so what is measured is what runs.

## Results

There are two sets of results. The newest is from two videos the model has
never seen. The older one, from the first demo, is kept below it.

### On two unseen videos (measured 2026-11-30)

Game 1 of two *gold* videos, `g5T1i-l9rrY` (184 s) and `QgVHJs1CWU0` (284 s).
Each was hand-labelled frame by frame before any draft of it existed, and no
model here trained on any part of either. The scene model is RunItBack's
first 14-class model (`2026-11-29_14class-g3-midval-sqrt`), trained on games 1
and 2 of the one labelled training video. It outputs 10 of the 14 classes. The
LLM is `gemini-4-hydrogen`, shown the middle frame of every segment (526
segments, 526 calls). Each draft is compared with the hand labels every 0.1 s.

| Measure | `g5T1i-l9rrY` | `QgVHJs1CWU0` |
|---|---|---|
| Small model alone, all game time | 52.0% | 51.3% |
| ...leaving out points within 0.1 s of a hand label's edge | 58.4% | 58.0% |
| LLM's label used everywhere | 62.1% | 62.9% |
| Best any labels could score on the model's segments | 76.5% | 77.9% |
| Share of game time where model and LLM agree | 46.6% | 53.6% |
| Share of that agreed time that is wrong | 25.2% | 24.3% |
| LLM answers that failed the code checks | 0 of 208 | 0 of 318 |

What this shows:

- **The model's confidence cannot be used to accept anything.** The rule is
  the lowest threshold with under 10% of accepted time wrong. No threshold
  meets it on either game.
- **"Both agree" is not safe as a whole**: a quarter of agreed time is wrong.
  It fails on the common player states: `both_grounded` (28.0% and 32.6%
  wrong), `one_airborne` (47.2%, 35.2%), `one_offstage` (19.2%, 25.2%) and
  `both_airborne` (26.7%, 56.7%).
- **It is safe for a few classes.** The classes were chosen on one game (at
  least 2 s agreed, under 10% wrong) and checked on the other, both ways:

  | Chosen on | Classes | Checked on the other game |
  |---|---|---|
  | `g5T1i-l9rrY` | `non_gameplay`, `respawning` | 9.2% of game time accepted, 1.9% of it wrong |
  | `QgVHJs1CWU0` | `non_gameplay`, `one_on_ledge`, `pre_game`, `respawning` | 11.8% of game time accepted, 5.0% of it wrong |

- **So about a tenth of a new game could be accepted without a person**, with
  this model and this LLM. The pipeline now accepts agreement on
  `non_gameplay` and `respawning` only, the list chosen on `g5T1i-l9rrY` and
  checked on `QgVHJs1CWU0`. `pre_game` and `one_on_ledge` are left out: they
  qualified only the other way round, from 3.5 s and 3.0 s of agreed time.
- **The LLM never answered `game_end`.** It called the GAME! screen gameplay
  on both videos (the 2 segments whose middle frame fell inside `game_end`). The small model finds that class well (93.5%
  and 100% recall). The frames it was shown come after the GAME! text has
  faded. The `game_end` definition was reworded afterwards to say so; the LLM
  has not been asked again with the new wording, so every LLM number here is
  from the older one (prompt `v2_9fc4f7cf`).
- **The LLM is better than the model at some classes and worse at others.**
  `one_offstage` recall is 82% and 81% (model 52%, 62%). Its `respawning`
  precision is 62% and 48% (model 80%, 80%).

Read these with care:

- **Two games, each about 3 to 5 minutes, one LLM run.** The per-class error
  rates rest on little time: `respawning` agreement is 7.5 s and 6.5 s,
  `pre_game` 3.5 s on one game and none on the other.
- **`finishing_blow`, `one_knocked_down` and `both_on_ledge` are close to
  untested.** The model cannot output them, and the games hold 1.1 s, 4.3 s
  and 0 s of them.
- **Retraining the same recipe gives a different score, so small
  differences between models mean nothing yet.** A second scene model,
  trained on all three games of the training video
  (`2026-11-30_14class-all-games-sqrt`), scored 49.8% and 40.7% without the
  LLM, which looked worse. RunItBack then retrained both recipes twice more,
  changing only the random seed. Over three runs each, the two-game recipe
  scored 49.1-52.0% on the first game and 47.0-51.7% on the second; the
  all-games recipe scored 49.8-51.3% and 40.7-54.9%. The ranges overlap, so
  these runs cannot say which recipe is better. The pipeline's results above
  are for one of those runs.
- The run used 1,394,952 input tokens and 988,685 output tokens (which
  includes the model's thinking), from the run's printed output.

### On game 3 of the training video (the first demo, 2026-11-24)

These are older results, with an older scene model (`heldout_g3`, 8 classes),
the older LLM question, the labels as they were then, and the accept rule of
the time: threshold 0.40, `respawning` and `one_on_ledge` never accepted on
the model's word, and agreement accepted on every class. The pipeline no
longer uses that rule, and the current code does not reproduce the
"accepted" rows below.
The small model was trained on games 1 and 2 only, so game 3 is the one game
of that video it has never seen. The evaluation refuses to score any other game of this video. Each draft
is compared with the hand labels every 0.1 s of game time (2,091 points).

**These results predate a label change.** On 2026-11-25 the GAME! screen at
the end of each game was relabelled from `non_gameplay` to `respawning`, to
match the written class definitions (4.05 s of game 3). Every number below was
measured against the labels before that change. The model-only numbers were
re-measured on 2026-11-26 against the new labels: accuracy 36.9% (was 35.7%),
segmentation ceiling 81.3% (81.3% before and after, to one decimal), 88.2% at
4 frames per second, and `respawning` precision 28.6% (was 20.6%). The LLM numbers have **not** been re-measured, so the tables below
keep the older, consistent set. The small model was trained before the change,
so it still learned GAME! as `non_gameplay`.

**They also predate the move to 14 classes** (2026-11-29). Three classes were
added: `pre_game`, `game_end` and `finishing_blow`. The LLM is now asked a
different question (which kind of screen, then the player states), and the
hand labels for this video did not contain the three new classes at the time. Nothing
below was measured with the new question. The model-only numbers were re-run
after the change and were the same. Game 3 has since been relabelled with
the three new classes (2026-11-29). Against those labels the old model scores
34.2%, and at threshold 0.40 it accepts 11 segments with 11.8% of the time
wrong (under the same old rule), which no longer meets the 10% rule.

#### The small model alone

| Measure | Value |
|---|---|
| Accuracy over all game time | 35.7% |
| Best any labels could score on the model's 218 segments ("segmentation ceiling") | 81.3% |
| Segments the model can be trusted with at threshold 0.40 | 11 of 218 (15.0% of game time, 5.4% of it wrong) |
| How often a `one_on_ledge` prediction is right | 9.0% |
| How often a `respawning` prediction is right | 20.6% |

The ceiling exists because a segment carries one label, and the model's
segments are cut on a 0.5 s grid while real scene changes fall anywhere.
Sampling 4 frames per second raises it to 88.2% (re-measured 2026-11-26 on the
new labels; the earlier 4 fps report read 88.3% and was overwritten), with
twice the segments.

#### With the LLM's second opinion

Two Gemini models were shown the middle frame of all 218 segments.

| Measure | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
|---|---|---|
| Accuracy if the LLM's label were used everywhere | **69.2%** | 50.5% |
| Answers that failed the code checks | 0 of 218 | 0 of 218 |
| Where model and LLM disagree: LLM right / model right / neither | 78.1 s / 6.1 s / 35.8 s | 56.6 s / 23.0 s / 53.8 s |
| Where they agree: share of that time that is wrong | 20.8% (of 84.1 s) | 22.6% (of 63.2 s) |
| Accepted without a person at threshold 0.40 | 61 of 218 segments | 46 of 218 |
| ...share of game time, and share of it wrong | 41.2%, 21.7% wrong | 32.4%, 22.2% wrong |
| Left for the person | 157 segments | 172 segments |

What this shows:

- **The LLM is far better than the small model** on an unseen game: 69.2%
  against 35.7%, with a ceiling of 81.3%.
- **"Both agree" is a weak reason to accept.** A fifth of the agreed time is
  wrong. Agreement on `one_on_ledge` is wrong 61.7% of the time, and on
  `respawning` 40.9% (`gemini-4-hydrogen`). The LLM's answer says more than
  its agreement with a weak model does. At the time that suggested routing on
  the LLM's answer alone. The two-video results above do not support it: the
  LLM alone scores 62.1% and 62.9% there.
- **Most segments still need a person**: 157 of 218, far more than a
  10-question cap. The rest of those are written as `needs_review`, carrying
  the LLM's label when it gave one and the model's otherwise.

#### Read the game-3 numbers with care

- **35.7% is not comparable to the model's own test score of 39.2%.** That
  figure used 490 frames taken from inside each labelled segment, at least
  0.15 s from its edges. This evaluation covers all game time, including the
  moments where the scene changes.
- **The threshold was chosen on game 3 and is reported on game 3**, because
  it is the only unseen game. The 5.4% error at that threshold is therefore
  optimistic, rests on 11 segments, and needs a second unseen video to confirm.
  On the two videos above the choice was made on one game and checked on
  the other (`--choose-on`, `--check-on`); no threshold met the rule.
- **Errors are counted by time**, so they include boundary error: 18.7% of
  game time cannot be right with these segments whatever label they get.
- **The LLM results are from before two changes**: one sentence added to the
  `non_gameplay` definition (the countdown before GO!), and the GAME! screen
  relabelled as `respawning`. They have not been re-measured with either.
- **The human step was run but not measured.** It pauses, takes answers,
  resumes and stops at the cap; how much a person's 10 answers improve a
  draft was not scored.
- **One video, one game, 209 seconds.** For other videos, see the two-video
  results above.

## Running it

It needs files that are not in this repo: the video, the hand labels (both in
a RunItBack checkout) and the trained model (`models/heldout_g3/`, or any
model folder named in `LABELER_MODEL_DIR`). Each draft records which model
and which LLM prompt produced it. What a run accepts without a person depends
on the model (see above). `heldout_g3`, the default, has no record: its 0.40
threshold was removed on 2026-11-30, because against the relabelled game 3 it
no longer met the 10% rule. So with the default model every segment goes to
the LLM and then to the person, up to 10 questions; the rest are written
with `needs_review: true`.

```
uv sync
uv run pytest                                  # no video or key needed
export GEMINI_API_KEY=...                      # from your keychain, not a file
uv run python -m labeler.run --game 3          # label a game; asks up to 10 questions
uv run python -m labeler.run --game 3 --no-llm --max-questions 0   # model only, nothing asked
uv run python -m labeler.evaluate --game 3 --llm                   # score against the hand labels
uv run python -m labeler.evaluate --choose-on VIDEO_A:1 --check-on VIDEO_B:1   # threshold and agree-classes from one game, checked on another
```

A question looks like this:

```
Question 1 of at most 10: 462.12-462.62 s (frame at 462.37 s: output/review/XUkRx6CpL04_462.37.jpg)
  1  one_on_ledge  (model, confidence 0.29)
  2  non_gameplay  (LLM: The match has not started yet, showing Wii Fit Trainer's pre-match entrance animation with the timer still at 7:00.00.)
  s  skip (leave it marked for review)   or type a class name
>
```

The draft is written to `output/<video>_g<game>_draft.json` in RunItBack's
label format, with the extra fields described in
[docs/DRAFT_FORMAT.md](docs/DRAFT_FORMAT.md). LLM answers are cached, so a
rerun asks nothing twice. The cache is keyed by the prompt, and the prompt is
built from RunItBack's class definitions (copied to
`runitback_shared/SCENE_CLASSES.md`): after a change to the definitions, the next run asks
about every segment again, and the evaluation writes a new report beside the
old one (the report's file name carries an id for the prompt).
`gemini-4-hydrogen` needs a paid Google tier: the free tier allowed 20
requests a day when this was built (seen during the runs, not recorded in a
file), and one game needs about 200.

| Read this | For |
|---|---|
| [PLAN.md](PLAN.md) | Settled decisions, module layout, what is not built |
| [CLASSES.md](CLASSES.md) | Where the 14 class definitions are (an exact copy of RunItBack's) and this pipeline's notes on them |
| [docs/DRAFT_FORMAT.md](docs/DRAFT_FORMAT.md) | The draft's fields and what the labelling tool can do with it |
| [docs/CONCEPTS.md](docs/CONCEPTS.md) | LangGraph, MCP and evaluation terms in plain words |

## Limits

- **No new video has been drafted yet.** Until 2026-11-30 the pipeline ran
  only on a video with a hand-label file, which is where each game's start
  and end came from. It can now take them from a label skeleton instead, but
  that has been tried only on a copy of the already-labelled video, and
  nobody has reviewed such a draft.
- **RunItBack's labelling tool can correct a draft, but has no review screen
  yet.** It keeps the draft's extra fields and marks what a person decides as
  `source: human`. It shows `needs_review` segments hatched, but it cannot
  jump between them or mark one as reviewed, and it does not show the model's
  and LLM's labels. Correcting a real draft in it has not been tried from
  this repo.
- **A second run on the same game is refused once a person has answered**,
  after its questions have been asked. The save check protects the earlier
  answers, and a new run does not yet read them back in.
- **The person sees one still frame per question**, in time order, and the
  paused run is held in memory: quitting loses the answers given so far.
- **The LLM sees one frame per segment**, so it cannot see a scene change
  inside a segment.
- **The three newest classes are barely tested.** `pre_game`, `game_end` and
  `finishing_blow` are defined partly by what comes before or after a frame,
  and the LLM sees one frame. On the two gold games it never answered
  `game_end`; the games hold 3.7 s of `pre_game` and 1.1 s of `finishing_blow`.

## Next

- **Fix the LLM's question so it recognises the GAME! screen**, then re-measure.
- **More hand-labelled training videos.** The small model has seen two games
  of one video.
- **A context agent for disagreements** (designed, never built; its unused
  settings were removed on 2026-12-01): an LLM that chooses which nearby
  frames to look at before answering. Code would limit it to one tool,
  4 frames and 2 seconds either side of the segment, and accept its answer
  only when it matches the model or the first LLM.
- **Draft an unlabelled video and time the review**, which is the real use.
  The pipeline can now take a game's start and end from a label skeleton
  (built 2026-11-30), but no new video has been drafted and reviewed yet, so
  whether a draft saves a person time is not measured.
- **Load an existing draft**, so a run reuses answers already given.
- **A review screen in RunItBack's labelling tool**, for going through the
  segments that need a person (what is missing is listed in
  [docs/DRAFT_FORMAT.md](docs/DRAFT_FORMAT.md)).
- **A full audit log**, beyond `source` per segment.
- **The retraining loop**: label a new video, retrain the small model, get
  better drafts.
