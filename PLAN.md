# Plan and decisions

What this pipeline is, the decisions it is built on, and what is not built.
The build steps of the first demo (2026-11-24) and the older result tables
were removed from this file on 2026-12-01; git history has them.

- Results: `README.md`. A few figures recorded nowhere else are at the end of this file.
- Terms (LangGraph, MCP, evaluation) in plain words: `docs/CONCEPTS.md`.
- The draft file and how the labelling GUI treats it: `docs/DRAFT_FORMAT.md`.
- What comes next across both repos: RunItBack's `docs/DEVELOPMENT.md`,
  "Labelling loop". The principle both follow: detection and models
  *propose*, a person *confirms*, and code *refuses* anything unconfirmed.

To run the LLM steps you need a Gemini API key exported as `GEMINI_API_KEY`
(from the macOS Keychain through `~/.zprofile`; never written to a file).

## Architecture

```
MCP server (only door to data)        LangGraph workflow (typed state)

  predict_segments(video, game) <---  predict
  get_frame(video, t) -> JPEG   <--      |
  save_draft_labels(...)        <-    next_segment <------------------------------+
     guardrails, in code                 |  (conditional edge: route)             |
                                         +- accepted on the model's word -> accept +
                                         +- otherwise ---> llm_opinion             |
                                         |                  +- agrees on a safe class -> accept
                                         |                  +- anything else -> human (interrupt)
                                         |                                      or, past the
                                         |                                      question cap, defer
                                         +- no segments left --> save_draft --> END
```

One segment is handled per trip round the loop. The graph is fixed code: the
LLM is called only where judgement is needed, and every decision about where a
segment goes is made by code.

| Actor | Job | Never does |
|---|---|---|
| Small model (ONNX) | First label for every frame, with a confidence | Decide alone, unless a threshold is recorded for that model (decision 21) |
| LLM | Says what each player is doing in one frame, with a reason | Pick the final class (code does, from the ranking), choose where a segment goes, touch files |
| Human | Settles what the two cannot; finishes the draft in the GUI | - |
| Code | Routing, the class ranking, all checks before saving | - |

## Decisions (settled; change them here first if they change)

1. **Python 3.12 via `uv`.** The system Python is 3.15.
2. **Pin `mcp>=1.30,<2`.** Version 2.x renamed FastMCP, and
   `langchain-mcp-adapters` 0.3.1 fails to import with it. Checked on
   2026-11-24: with `mcp` 1.30.0, `langgraph` 1.2.24, `onnxruntime` 1.32.0,
   `opencv-python-headless` 5.1.0 and `numpy` 2.5.5 on Python 3.12, all the
   imports work, the model loads and the video reads.
3. **Graph nodes call MCP tools with the plain `mcp` client**
   (`ClientSession.call_tool`), not `langchain-mcp-adapters`. The adapter exists
   to hand tools to an LLM that chooses which to call. Here, fixed code calls
   each tool at a fixed point, so the plain client is smaller and easier to
   explain. (This replaces the earlier plan to use the adapter.)
4. **Routing rules are pure functions** in `routing.py`, used by both the graph
   and the evaluation, so what is measured is exactly what runs.
5. **A segment goes to the first-opinion LLM if** the model has no recorded
   threshold, its `min_confidence` is below the threshold, **or** the model's
   label is on that model's never-alone list (decision 21). Until 2026-11-30
   the list was fixed at `respawning` and `one_on_ledge`, which `heldout_g3`
   predicts 5x too often.
6. **The LLM reports what the frame shows, and code picks the class.** The LLM
   returns JSON: `screen` (one of non_gameplay, pre_game, game_end,
   finishing_blow, or gameplay), `state_a`, `state_b` (each one of respawning,
   offstage, on_ledge, knocked_down, airborne, grounded) and `reason`.
   `classes.py` applies the order of checks and the ranking from the class definitions:
   a whole-screen class stands on its own, and only plain gameplay is worked
   out from the two states. Anything that fails validation counts as a
   disagreement. (Until 2026-11-29 the answer had `gameplay` and
   `finishing_blow_zoom` flags, and a zoom had no class.)
7. **Model and LLM agree on a class recorded as safe for that model ->
   accepted**, `source: model`, with the LLM's label and reason recorded next
   to it. Agreement on any other class goes to the person. (Until 2026-11-30
   agreement was accepted on every class; on the gold games a quarter of
   agreed time was wrong. See decision 21.)
8. **Model and LLM disagree -> the person.** A *context agent* was designed
   for this (an LLM that picks nearby frames to look at before answering,
   limited by code to one tool, 4 frames and 2 s either side) but never
   built. Its unused settings and routing branch were removed on 2026-12-01;
   the design is in git history (this file before that date).
9. **A segment goes to the human if** the LLM's answer is invalid, the two
   disagree, or they agree on a class not recorded as safe for the model.
10. **Question cap.** After `MAX_QUESTIONS` human questions in a run, further
   segments bound for the human are *deferred*: written to the draft with
   `needs_review: true`. They take the LLM's label when it gave one
   (`source: llm`), otherwise the model's (`source: model`). This is the
   `DEFERRED_LABEL` setting, chosen from the evaluation: on disagreements the
   LLM is right far more often than the model (README, results). A question the
   person skips is deferred the same way. Deferred segments count as human
   work, never as auto-accepted.
11. **Bounds tolerance 0.05 s.** The ground-truth file's own first game-3 label
    starts at 437.1 s while the game starts at 437.1167 s, so a strict bounds
    check would reject real human labels.
12. **Draft path: `output/<video_id>_g<game>_draft.json`**, so a run on one game
    cannot replace another game's draft.
13. **Sampling: 2 frames per second** (config value). Each sampled frame stands
    for the 0.5 s around it. Human segments are often shorter than that, so
    some boundaries will be off. The evaluation measures how much this costs
    (the "segmentation ceiling" in the README's results).
14. **LLM provider: Google Gemini**, key in `GEMINI_API_KEY`. The first
    opinion runs on **`gemini-4-hydrogen`**, on a paid tier. Measured on
    2026-11-24: Google's free tier gives it 20 requests a day, and
    `gemini-3.5-flash` the same, while one game needs about 200.
    `gemini-3.5-flash-lite`, an older, lighter model, ran all 218 segments on
    the free tier and is the free fallback (`--llm-model`); it is clearly
    weaker (README, game-3 results). `gemini-3.8-flash` and `gemini-3.7-flash` answered
    only "busy" that evening. JSON output with a fixed answer shape works on
    every model that answered.
    Free-tier content is used by Google to improve its products. Answers are
    cached per model, so changing model needs no code change. The limits and
    "busy" replies above were observed during the runs, not recorded in a file.
15. **The scene model is a setting** (`LABELER_MODEL_DIR`, default
    `models/heldout_g3`), added 2026-11-27. A model is identified by the
    SHA-256 of its file, never by its folder's name. Two things follow the
    model, in code: the games it may be scored on (the table in `config.py`
    first; for an unlisted model, the `run.json` RunItBack writes beside it;
    otherwise none), and the confidence threshold (measured per model; a model
    with none is never trusted on its word alone). Report names carry the
    model's name.
16. **Each draft records what produced it** (`produced_by` on the game: the
    scene model's name and file hash, the LLM and its prompt id). The MCP
    server fills in the scene model itself. Details in `docs/DRAFT_FORMAT.md`.
17. **14 classes** (2026-11-29), the same list as RunItBack's label tool:
    the 11, plus `pre_game`, `game_end` and `finishing_blow`. The definitions
    are RunItBack's, copied whole and never edited here (decision 23).
18. **Testing and training use different videos** (the owner's decision,
    2026-11-27). A *gold* video is test data only: one game is labelled by
    hand, blind, and no game of it is ever trained on. A *training* video is
    drafted by this pipeline and reviewed. A label the model helped to make
    cannot be used to score that model: on game 3 (first prompt, labels before
    the GAME! relabel), 41% of game time was
    accepted without a person looking and 22% of it was wrong, so the model
    would be marked right on its own mistakes. RunItBack keeps gold label
    files in `gold_labels/`, marked `"role": "gold"`.
19. **Gold-game guards, in code:**
    - A model is scored on a gold game only if the label file is a gold file
      **and** the model's training record (the table in `config.py`, or
      `split.train_games` in its `run.json`) shows no game of that video. A
      model with no training record, or an empty one, is scored on no gold game.
    - A gold game cannot be drafted until its hand labels cover it from start
      to end, with at most `GOLD_MAX_UNLABELLED_SEC` (2 s) unlabelled:
      `predict_segments` and `save_draft_labels` both refuse it. This keeps
      gold labelling blind, including for a game saved part-way through.
    - A label file must name the video it was opened for, exactly. A file
      system that ignores letter case cannot be used to pass a video off under
      another id.
    - A draft of a gold game is marked `"role": "gold"`. It is for measuring
      only, and RunItBack's training refuses any file marked gold.
    - A video with label files in both folders, or whose folder and `role`
      disagree, is refused.
20. **The threshold is chosen on one game and checked on another**
    (`evaluate --choose-on A --check-on B`). The rule is fixed in code: the
    lowest threshold in the sweep whose accepted time is under
    `MAX_AUTO_ACCEPT_ERROR` (10%) wrong on game A, counting only segments
    accepted on the model's word alone. The number to quote is game B's. The
    command writes a report and changes nothing: a person records the result
    in `ACCEPT_RULE_BY_MODEL`.
    With `--llm` the same command also chooses the classes on which "model and
    LLM agree" is safe: a class qualifies if the two agreed on it for at least
    `MIN_AGREED_SEC` (2 s) on game A and under 10% of that time was wrong.
    Game B's row is the one to quote.
21. **What is accepted without a person is recorded per scene model**
    (`ACCEPT_RULE_BY_MODEL` in `config.py`, by the model file's hash): a
    threshold for the model's word alone, classes never accepted alone, and
    the classes accepted on agreement. A model with no record has nothing
    accepted. This replaced the fixed `CONFIDENCE_THRESHOLD` and
    `NEVER_AUTO_ACCEPT` on 2026-11-30. Recorded so far:
    `2026-11-29_14class-g3-midval-sqrt` has no threshold and accepts agreement
    on `non_gameplay` and `respawning`. `heldout_g3` has no record: its 0.40
    threshold was removed, being 11.8% wrong against the relabelled game 3.
22. **A game's bounds come from the hand-label file, or else from a label
    skeleton** (built 2026-11-30; the format was agreed with RunItBack). A
    skeleton is RunItBack's list of a video's games as its detection found
    them, with no labels (`data/scene_classifier/skeletons/<video_id>.json`).
    It lets the pipeline draft a video nobody has labelled. The rules, all in
    code (`label_files.resolve_game`, called by the server's `game_bounds()`):
    - The hand-label file's bounds win for every game it has. The skeleton
      supplies bounds only for a game no label file has.
    - A video whose skeleton and label file give different roles (training,
      gold) is refused outright.
    - A game of a video marked gold is never drafted from skeleton bounds.
      It must be in the hand-label file and labelled first (decision 19 still
      applies). Limit: for a video with no label file, the skeleton's `role`
      is the only mark, and it is typed by whoever made the skeleton. A gold
      video given a skeleton that says `training`, before its label file
      exists, would be drafted. Code here cannot catch that.
    - A skeleton game is cut back where its edge runs into a game the label
      file has. It is refused if one lies inside the other, or if the
      skeleton game is no longer an empty game with status `skeleton`.
    - A draft made from a skeleton is marked `status: draft` and keeps the
      skeleton's other fields. `bounds_confirmed` is true only if the
      skeleton says true and no edge was cut; otherwise false. Only
      RunItBack's labelling tool confirms bounds or calls a game labelled.
    - The skeleton's detection warnings are returned, printed and kept in the
      draft. They never block a draft.
    RunItBack's tool that writes skeletons was in its pull request #24, not
    yet merged, when this was built. Tried on its three skeletons that day:
    `XUkRx6CpL04` games 1-3 and `QgVHJs1CWU0` game 1 took the hand-label
    bounds; `QgVHJs1CWU0` games 2 and 3 were refused (gold, not labelled);
    and every game of `g5T1i-l9rrY` was refused, because its skeleton said
    `training` while its hand labels are gold. RunItBack remade that
    skeleton as gold the same day; after that its game 1 took the hand-label
    bounds and its games 2 and 3 were refused as unlabelled gold games.
23. **What this repo shares with RunItBack is copied by a script, never by
    hand** (2026-12-01). `scripts/sync_from_runitback.py` reads four things
    out of RunItBack's git history at a named commit and writes them to
    `runitback_shared/`, with the commit and each file's hash in
    `SOURCE.json`: the label format's rules (`label_format/README.md`, copied
    as `LABEL_FORMAT.md`), the class definitions (`docs/SCENE_CLASSES.md`), the class
    schema (`label_format/schemas/runitback.json`) and the label-format cases
    (`label_format/cases/`). A test fails if a copied file no longer matches
    its recorded hash (it cannot compare with RunItBack itself, which
    GitHub's test run cannot see).
    - The LLM's prompt is built from the copied definitions, and a test
      checks that `classes.py` lists the schema's classes in the same order.
      Before this the definitions were copied into `CLASSES.md` by hand.
    - `tests/test_label_format.py` runs the round-trip cases through this
      repo's label-file reader and its one writer. The edit cases and the
      import cases are copied but not run: nothing here edits segments, and
      importing is RunItBack's. If a case fails, it is not edited here;
      RunItBack is told.
    - Reading a label file maps the oldest files' `scene_class` to `class`
      and changes nothing else.
    - `save_draft_labels` is not a load-and-save. It still refuses a segment
      field it does not know (so the workflow cannot invent fields), which
      means a segment carrying `spot_check` cannot be saved through it yet.
      Whether to allow that field is open.
    - Since 2026-12-03 the schema has three required per-game fields:
      `stage`, `character_p1`, `character_p2`. A draft carries whichever of
      the schema's per-game fields the game has in the hand-label file (the
      ids are read from the copied schema), and every other field of a skeleton's
      game. It carries nothing about the hand labels themselves
      (`labelled_by`, `mode`, `status`), and no other game or file field
      of a hand-label file, detection fields and unknown fields included: a
      draft is a new file, not a save of that file, which is a deliberate
      exception to the format's "unknown fields are kept". This pipeline does not work out a
      stage or a character; RunItBack's import refuses a labelled game where
      one is unset, so a person sets them during review.
24. **A benchmark video is never drafted as a training video** (2026-12-03).
    RunItBack lists the videos that must not be labelled as training data
    (`label_format/schemas/runitback/videos.json`, described in
    `runitback_shared/LABEL_FORMAT.md`, "Videos not to label"). A video with
    the reason `benchmark` is one RunItBack's stock-loss benchmark or
    game-detection tests are measured on. Its import refuses such a video as
    training, so a draft of one would be wasted work, and training on one
    would inflate the benchmark. `label_files.resolve_game` checks the list
    for every video whose role is training, which stops `predict_segments`
    and `save_draft_labels`.
    - The list is read from the RunItBack folder each time, not copied into
      `runitback_shared/`. It changes whenever a video is labelled or
      measured on, and a copy that is out of date would let a new benchmark
      video through.
    - `benchmark` stops a draft, and so does any reason this code does not
      know (added 2026-12-03), with an error that names it. RunItBack's
      format says a new reason may be added and a tool treats one it does
      not know as blocking: a new reason exists to keep a video out of
      training, and code that ignored it would let that video through. The
      known reasons are `benchmark`, `labelled` and `gold`. `labelled` is
      for community labellers; this pipeline drafts labelled games on
      purpose, to score the draft against them. A gold video's role
      comes from its gold label file (decision 19), so a gold video is not
      checked against the list. But a video the list calls `gold` whose
      label files here make it a training video is refused: the two
      disagree. That catches part of the limit in decision 22, a gold video
      given a skeleton that says `training`, once RunItBack's list has the
      video as gold. When RunItBack adds a reason, this code is changed to
      say what it means for a draft.
    - A list entry with no reasons is an entry this code cannot read.
    - A gold video is not checked against the list. A benchmark video may be
      gold, and the gold rules keep it out of training.
    - If the list is missing, is not `list_format` 1, or has an entry this
      code cannot read, no training video is drafted.
    - The id is compared whole and exactly.
    - A run prints a warning when the list in the folder differs from the
      one on the folder's record of GitHub's `main` (`origin/main`), or when
      that cannot be checked. It is found with two read-only git commands
      run in that folder (`rev-parse`, `show`). A difference is also
      reported when the folder is ahead of `main`. Nothing is fetched, so the warning is only as
      fresh as the folder's last fetch. Reading the list from GitHub was
      considered and not done: drafting would then need the network. The
      warning is returned by the tools and printed; it is not written into
      the draft, and it never blocks one.
    - Evaluation gets its predictions from `predict_segments`, so the same
      refusal applies there: a training video is not evaluated while the
      list cannot be read. Only its own reading of the hand labels skips the
      list. It prints the warning too.
    - Limit: a benchmark video with no label file and no skeleton is refused
      as "no game list", as before.

## Layout

```
labeler/
  config.py      paths, sample rate, accept rules per model, caps, LLM provider and model id
  classes.py     the 14 classes, the 6 player states, the ranking -> class   (pure)
  guardrails.py  validate_segments(): every check before a save            (pure)
  routing.py     after_predict(), after_llm()                              (pure)
  label_files.py finds a video's hand-label file, its skeleton, and its role (training or gold); checks RunItBack's video list
  inference.py   preprocessing + ONNX + class_mapping.json   (server only)
  server.py      the MCP server: 3 tools
  mcp_client.py  opens the server, wraps the 3 tool calls
  llm.py         label_frame() -> the LLM's class and reason; check_answer(); answer cache
  graph.py       state, nodes, build_graph()
  run.py         CLI: runs the graph, asks the human, resumes
  evaluate.py    evaluation, threshold sweep, threshold chosen on one game and checked on another
runitback_shared/  RunItBack's label-format rules and cases, class definitions and class schema (copied, never edited)
scripts/         sync_from_runitback.py, check_secrets.py, hooks/pre-commit
tests/           unit tests; no video, model, key or RunItBack checkout needed
docs/            CONCEPTS.md, DRAFT_FORMAT.md
output/          drafts, review frames, caches, evaluation results (gitignored)
```

Only `server.py` and `inference.py` may open the video, the model, the
hand-label files, the skeletons or RunItBack's video list (found through
`label_files.py`). The one
exception is `evaluate.py`, which reads the human labels of a game to score
the draft; it is not part of the pipeline.

## How the parts work

**The three MCP tools** (`server.py`). On all of them, `video_id` must match
`^[A-Za-z0-9_-]{11}$` and exist in the video cache, so a caller cannot pass a
path; the game must exist; and `t_sec` must be inside the video.

- `predict_segments(video_id, game_number)` takes only the game's start, end
  and stage from the label file or skeleton (one function, `game_bounds()`),
  never its labels. It samples at `SAMPLE_FPS`, reading forward through the
  video, classifies in batches of 32, and merges neighbouring frames with the
  same class into segments. A boundary falls halfway between two sampled
  frames and times are rounded to 0.01 s. Each segment gets `class`,
  `start_sec`, `end_sec`, `mean_confidence`, `min_confidence` and `n_frames`.
  The result is cached in `output/cache/`, keyed by video, game, sample rate
  and model file, and reused only while the game's bounds are unchanged.
- `get_frame(video_id, t_sec, max_width=1280)` returns one frame as a JPEG.
- `save_draft_labels(...)` runs every check before anything is written. The
  checks are listed in `docs/DRAFT_FORMAT.md` ("Checks before a draft is
  written"); each is in `guardrails.py` or `server.py` with a unit test. On
  failure nothing is written and the result lists every broken rule, naming
  the segment. The file is written to a temporary name, then renamed, so a
  crash cannot leave half a file.

The server can be tried on its own with the MCP inspector:
`npx @modelcontextprotocol/inspector uv run python -m labeler.server`.

**The graph** (`graph.py`). The state is a `TypedDict`: the video and game,
the list of segments, a cursor for the current one, how many questions were
asked, the accept rule in force and the save result. `mcp_client.py` starts
the server as a child process over stdio and wraps the three tool calls.
`recursion_limit` is set explicitly: LangGraph stops a run after a fixed
number of steps to catch accidental loops, and this loop is intended.

**The LLM step** (`llm.py`). The `llm_opinion` node fetches the segment's
middle frame through `get_frame` and asks for `{screen, state_a, state_b,
reason}`; `check_answer()` validates the answer in code and `classes.py` works
out the class. Answers are cached in `output/cache/llm/`, keyed by video,
time, model id and prompt id, so a rerun or an evaluation costs nothing new.
The evaluation asks about every segment once, then reports LLM-only accuracy,
agreement per class, and who is right when the two disagree.

**The human step.** The `human` node calls `interrupt()` with the times, both
labels, the confidence and the LLM's reason. The run pauses and a checkpointer
(`InMemorySaver`) holds the state. `run.py` saves the frame to
`output/review/`, prints the question and resumes with
`Command(resume=answer)`: `1` takes the model's label, `2` the LLM's, or a
class name; the answer is checked against the class list in code. The node
has no side effects before `interrupt()`, because LangGraph runs it again from
its first line on resume. `AsyncSqliteSaver` in place of `InMemorySaver` would
let a run be quit and picked up later; not built.

## Known limits

- **No draft of a new video has been made or reviewed**, so whether a draft
  saves a person time is not measured.
- **The labelling GUI can correct a draft, but has no review screen yet**
  (`docs/DRAFT_FORMAT.md`). Correcting a real draft in it has not been tried
  from this repo.
- **A second run on the same game is refused once a person has answered.**
  The save check will not let a later run change or drop a `source: human`
  segment, and a new run does not read the earlier answers back in. The
  refusal comes at the end, after the new run's questions have been asked, so
  those answers are lost. To run again, move the old draft aside first.
- **The human sees one question at a time in the terminal**, with the frame
  saved to `output/review/`. The paused state is held in memory, so quitting
  mid-run loses the answers given so far.
- **The LLM sees one frame per segment**, the middle one. A segment that
  mixes two scenes gets one label, and a class defined by what comes before
  or after (`pre_game`, `game_end`, `finishing_blow`) may not be decidable.
- **Results come from two gold games and one training video.** Retraining
  the same recipe with another seed moves a gold score by up to 14 points.

## Not built

- **Load an existing draft**, so a run reuses answers already given.
- **Spot checks** (agreed with RunItBack): mark a seeded random sample of
  accepted segments `spot_check: true`, with the seed and rate in
  `produced_by`. The review screen sets each to `"confirmed"` or
  `"corrected"`. `"corrected"` means the class was wrong; a boundary-only fix
  is `"confirmed"`. The verdict is never guessed from `source`.
- **A fix for `game_end`.** The LLM never answered it on the gold games; the
  two frames it saw show a KO blast and no GAME! text. The definition was
  reworded since (prompt now `v2_d854a784`); the LLM has not been asked with it.
- **The context agent** (decision 8).
- An optional start and end time, to run on a short stretch and limit LLM cost.
- A full audit log, beyond `source` per segment.
- A routine for hand-checking a sample of each new draft, since a new video's
  draft has no measured accuracy (the spot checks above are the agreed form).
- Making it general-purpose. Only `classes.py`, the copied definitions, the
  model files and the "game" grouping are specific to Smash.

A community web labeller is a separate repo. It labels from nothing and does
not use this pipeline.

Dropped: routing on the LLM's answer instead of the model's confidence. The
LLM alone scores 62.1% and 62.9% on the gold games, which is not enough.

## Figures recorded only here

Measured 2026-11-30 on game 1 of `g5T1i-l9rrY` (A) and of `QgVHJs1CWU0` (B),
2 frames per second, compared every 0.1 s of game time; scene model
`2026-11-29_14class-g3-midval-sqrt`, LLM `gemini-4-hydrogen`, prompt
`v2_9fc4f7cf`. The reports are in `output/eval/` (not committed). The main
results from the same run are in the README.

- Where the model and the LLM disagree: model right / LLM right / neither is
  31.6 s / 50.3 s / 16.6 s on A and 30.5 s / 63.3 s / 37.7 s on B.
- The model over-predicts `pre_game`: 8.0 s against 0.1 s true on A, 30.0 s
  against 3.6 s on B.
- On game 3 of `XUkRx6CpL04`, against the relabelled ground truth, model
  only: the two-game 14-class model scores 44.4%; `heldout_g3` scores 34.2%.
  The two-game model's confidence was a poor guide there: at threshold 0.40
  it accepted 8 segments (4.5 s), and 44.4% of that time was wrong.
- Seeded retrains, model only, same method ("away" leaves out points within
  0.1 s of a hand label's edge):

  | Run | A, all time | A, away | B, all time | B, away |
  |---|---|---|---|---|
  | two-game recipe, unseeded (the labeller's model) | 52.0% | 58.4% | 51.3% | 58.0% |
  | two-game recipe, seed 1 (`dbb74a78`) | 51.4% | 55.7% | 51.7% | 54.9% |
  | two-game recipe, seed 2 (`fdde8c59`) | 49.1% | 54.0% | 47.0% | 50.3% |
  | all-games recipe, unseeded | 49.8% | 56.5% | 40.7% | 44.8% |
  | all-games recipe, seed 1 (`d228e9fb`) | 50.2% | 54.9% | 54.9% | 60.4% |
  | all-games recipe, seed 2 (`6fad84a3`) | 51.3% | 56.1% | 48.6% | 52.1% |

  The two recipes cannot be ranked from these runs. Game-3 test accuracy
  (37.1%, 43.6% and 55.0% for the three two-game runs, as RunItBack reported)
  does not track the gold score. Recall was steady in all six runs for
  `non_gameplay` (86-99%) and `respawning` (67-72%); precision less so
  (83-100% and 53-97%). `one_on_ledge` recall ranged from 4% to 71%. In the
  four seeded runs, `game_end` recall fell to 48% / 41% in one against
  94% / 100% in the other three. No accept rule was changed from these numbers.

From the first demo, game 3 of `XUkRx6CpL04` with `heldout_g3` (measured
2026-11-24 to 26, under the labels, prompt and accept rule of the time; the
README's game-3 section has the main results and their conditions):

- Model-only accuracy at the 419 sampled frames: 36.3%, and 37.5% after the
  GAME! relabel of 2026-11-25.
- The threshold sweep runs from 0.15 to 0.95 in steps of 0.05. On game 3 no
  segment's lowest frame confidence reaches 0.85; the highest is 0.80.
- At 4 frames per second the game has 421 segments instead of 218, so twice
  the LLM calls. The 4 fps ceiling was first reported as 88.3%; that report
  was overwritten and the re-measured figure is 88.2%.
- With `gemini-4-hydrogen`, the model and the LLM agreed on `one_on_ledge`
  for 6.0 s and on `respawning` for 11.0 s; they disagreed for 120.0 s
  (133.4 s with `gemini-3.5-flash-lite`).
- That hydrogen run made 213 calls: 476,055 input tokens and 273,263 output
  tokens, from the run's printed output. 5 of the 218 answers came from the
  cache.
- At threshold 0.40 the model alone was trusted for 11 of 218 segments (31 s);
  25 of those 31 seconds are the opening non-gameplay screen. After the
  2026-11-25 relabel it was still 11 segments, 5.4% wrong.
- The sweep also has an "accept everything" point besides its thresholds.
- Under the first prompt the LLM could flag a finishing-blow zoom: 5 segments
  with `gemini-4-hydrogen`, 17 with `gemini-3.5-flash-lite`. Whether the
  flags were right was not measured (the labels had no zoom class then).
- With `gemini-3.5-flash-lite`, the model and the LLM agreed on
  `one_on_ledge` for 6.0 s, 61.7% of it wrong, and never agreed on
  `respawning`.
- The reports behind the game-3 LLM table are
  `output/eval/XUkRx6CpL04_g3_2fps_llm_<model>_v1_1ac4020f.md` (prompt
  `v1_1ac4020f`). Running `uv run python -m labeler.evaluate --game 3` today
  gives a different threshold sweep and writes over a saved report of the
  same name.
- How time is compared: at every 0.1 s of the game, because RunItBack's GUI
  rounded labels to 0.1 s when most of these were made (it now stores a time
  per frame). Points no human label covers, such as the 0.1 s gap at
  493.4-493.5 s, are left out.
