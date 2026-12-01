# Build plan - first demo

Goal: a small working demo that pre-labels **game 3** of `XUkRx6CpL04`, routes
uncertain segments to a human, writes a draft label file the RunItBack GUI can
open, and **measures itself against the human labels**. Working and measured
beats feature-complete.

Keep the code small and readable enough that every part can be explained.
Plain-terms definitions of the LangGraph and MCP ideas used here are in
`docs/CONCEPTS.md`. The draft file format and how it meets the labelling GUI
are in `docs/DRAFT_FORMAT.md`.

The first demo (steps 1-6 and 8 below) is built. What comes after it, and the
order agreed with RunItBack, is in "After the first demo" at the end.

## Before running (owner)

- **A Gemini API key** from Google AI Studio, exported as `GEMINI_API_KEY`
  from `~/.zprofile`, which reads it from the macOS Keychain. The key itself
  is never written to a file. Steps 1-4 run without one; the LLM steps need it.

## Architecture

```
MCP server (only door to data)        LangGraph workflow (typed state)

  predict_segments(video, game) <---  predict
  get_frame(video, t) -> JPEG   <--      |
  save_draft_labels(...)        <-    next_segment <---------------------------------+
     guardrails, in code                 |  (conditional edge: route)                |
                                         +- confident --> accept --------------------+
                                         +- unsure -----> llm_opinion                |
                                         |                  +- agrees on a safe class -> accept
                                         |                  +- disagrees -> context_agent
                                         |                  |                 +- sides with one -> accept
                                         |                  |                 +- can't tell, or
                                         |                  |                 |  a third answer --+
                                         |                  +- invalid ---------------------------+-> human (interrupt)
                                         |                                                        |   or, past the question
                                         |                                                        |   cap, defer
                                         +- no segments left --> save_draft --> END
```

One segment is handled per trip round the loop. Most of the graph is fixed
code, and that is deliberate: LLMs are called only where judgement is needed,
and every decision about where a segment goes is made by code.

The context agent is the one agentic part: an LLM that chooses its own next
action (which frame to look at) in a loop. Everything around it is fixed.

### Who does what

| Actor | Job | Never does |
|---|---|---|
| Small model (ONNX) | First label for every frame, with a confidence | Decide alone, unless a threshold is recorded for that model (decision 21) |
| First-opinion LLM | Says what each player is doing in one frame, with a reason | Pick the final class (code does, from the ranking), choose where a segment goes, touch files |
| Context agent (LLM with a tool) | Settles a disagreement by choosing nearby frames to look at, then says what each player is doing | Call any tool but `get_frame`, look outside its time window, exceed its frame limit, pick the final class |
| Human | Settles disagreements; finishes the draft in the GUI | - |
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
   `classes.py` applies the order of checks and the ranking from `CLASSES.md`:
   a whole-screen class stands on its own, and only plain gameplay is worked
   out from the two states. Anything that fails validation counts as a
   disagreement. (Until 2026-11-29 the answer had `gameplay` and
   `finishing_blow_zoom` flags, and a zoom had no class.)
7. **Model and LLM agree on a class recorded as safe for that model ->
   accepted**, `source: model`, with the LLM's label and reason recorded next
   to it. Agreement on any other class goes to the person. (Until 2026-11-30
   agreement was accepted on every class; on the gold games a quarter of
   agreed time was wrong. See decision 21.)
8. **Model and LLM disagree -> the context agent** (when
   `USE_CONTEXT_AGENT` is on). It gets the dispute and one tool, `get_frame`,
   and chooses which nearby frames to look at before answering. Its limits are
   enforced by the code that runs its tool calls, not by its prompt: at most
   `CONTEXT_MAX_FRAMES` (4) frames, only times within `CONTEXT_WINDOW_SEC`
   (2.0 s) of the segment and inside the game, and no other tool. A call that
   breaks a limit is not run; the agent gets an error message back instead.
   - Its class matches the model's or the first LLM's -> accepted,
     `source: llm`.
   - It says it cannot tell, gives a third class, or gives an invalid answer
     -> the human.
9. **A segment goes to the human if** the first LLM's answer is invalid, the
   two agree on a class not recorded as safe for the model, or
   the context agent did not settle it. With `USE_CONTEXT_AGENT` off, every
   disagreement goes straight to the human. The switch exists so the agent can
   be turned off if its measured error rate is too high.
10. **Question cap.** After `MAX_QUESTIONS` human questions in a run, further
   segments bound for the human are *deferred*: written to the draft with
   `needs_review: true`. They take the LLM's label when it gave one
   (`source: llm`), otherwise the model's (`source: model`). This is the
   `DEFERRED_LABEL` setting, chosen from the evaluation: on disagreements the
   LLM is right far more often than the model (see Results). A question the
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
    (the "segmentation ceiling" below).
14. **LLM provider: Google Gemini**, key in `GEMINI_API_KEY`. The first
    opinion runs on **`gemini-4-hydrogen`**, on a paid tier. Measured on
    2026-11-24: Google's free tier gives it 20 requests a day, and
    `gemini-3.5-flash` the same, while one game needs about 200.
    `gemini-3.5-flash-lite`, an older, lighter model, ran all 218 segments on
    the free tier and is the free fallback (`--llm-model`); it is clearly
    weaker (see Results). `gemini-3.8-flash` and `gemini-3.7-flash` answered
    only "busy" that evening. JSON output with a fixed answer shape works on
    every model that answered. Tool calls are still to be tested in step 7.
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
    the 11, plus `pre_game`, `game_end` and `finishing_blow`. `CLASSES.md` is
    a copy of RunItBack's master and is re-copied whole, never edited here.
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
23. **The label format is RunItBack's, and its shared cases are run here**
    (2026-12-01). RunItBack fixes label format 1 as data files
    (`label_format/cases/` there). `scripts/sync_label_format.py` copies them
    into `tests/label_format_cases/` from a named RunItBack commit and records
    the commit and each file's hash; a test fails if a copied case no longer
    matches its recorded hash (it cannot compare with RunItBack itself, which
    GitHub's test run cannot see). `tests/test_label_format.py` runs the 8 round-trip cases through
    this repo's label-file reader and its one writer. The 23 edit cases are
    copied but not run: nothing here labels a span, cuts, deletes or moves an
    edge. If a case fails, the case is not edited here; RunItBack is told.
    - Reading a label file maps the oldest files' `scene_class` to `class`
      and changes nothing else.
    - `save_draft_labels` is not a load-and-save. It still refuses a segment
      field it does not know (so the workflow cannot invent fields), which
      means a segment carrying `spot_check` cannot be saved through it yet.
      Whether to allow that field is open.

## Layout

```
pyproject.toml
labeler/
  config.py      paths, sample rate, accept rules per model, caps, LLM provider and model id
  classes.py     the 14 classes, the 6 player states, the ranking -> class   (pure)
  guardrails.py  validate_segments(): every check before a save            (pure)
  routing.py     after_predict(), after_llm(), after_context()             (pure)
  label_files.py finds a video's hand-label file, its skeleton, and its role (training or gold)
  inference.py   preprocessing + ONNX + class_mapping.json   (server only)
  server.py      the MCP server: 3 tools
  mcp_client.py  opens the server, wraps the 3 tool calls
  llm.py         label_frame() -> the LLM's class and reason; check_answer(); answer cache
  context_agent.py  the tool-calling loop and its limits (step 7)
  graph.py       state, nodes, build_graph()
  run.py         CLI: runs the graph, asks the human, resumes
  evaluate.py    evaluation, threshold sweep, threshold chosen on one game and checked on another
tests/           unit tests for the three pure modules
docs/            CONCEPTS.md, DRAFT_FORMAT.md
output/          drafts, review frames, caches, evaluation results (gitignored)
```

Only `server.py` and `inference.py` may open the video, the model, the
hand-label files or the skeletons (found through `label_files.py`). The one exception is
`evaluate.py`, which reads the human labels of a game to score the draft; it
is not part of the pipeline.

## Steps, in order (each one ends in something runnable)

Time estimates total about 10.5 hours. The order puts a measured result early. If
time runs out, see "Cut lines" below.

### 1. Setup (30 min)
- `uv init`, Python 3.12. Dependencies: `langgraph`, `mcp>=1.30,<2`,
  `onnxruntime`, `opencv-python-headless`, `numpy`, `pytest`. The LLM client is
  added in step 5.
- `config.py`: RunItBack root, video id, model directory, `SAMPLE_FPS = 2`,
  `CONFIDENCE_THRESHOLD` (placeholder until step 4 measures it),
  `NEVER_AUTO_ACCEPT = {"respawning", "one_on_ledge"}`, `MAX_QUESTIONS`,
  `BOUNDS_TOLERANCE_SEC = 0.05`.
- `classes.py`: the classes (11 at first, 14 since 2026-11-29), the 6 states, the ranking, and
  `scene_from_states(screen, state_a, state_b)`. Unit tests use the examples
  in `CLASSES.md` (one offstage + one on ledge -> `one_offstage`, and so on).

**Done when:** `uv run pytest` passes.

### 2. MCP server (2 h)
- `inference.py`: the four preprocessing lines from `CLAUDE.md`, an ONNX
  session, softmax, and the class order read from `class_mapping.json`.
- `predict_segments(video_id, game_number)`:
  - reads the game's `start_sec`/`end_sec` from the ground-truth file's `games`
    entry, and never its `labels`
  - does this lookup in one small function (`game_bounds()`), so other sources
    of game times can be added later without touching the rest
  - samples at `SAMPLE_FPS`, reading forward through the video (faster than
    seeking to each frame), and classifies in batches of 32
  - merges consecutive frames with the same class into segments; a boundary
    falls halfway between two sampled frames, and times are rounded to 0.01 s
  - each segment gets `class`, `start_sec`, `end_sec`, `mean_confidence`,
    `min_confidence`, `n_frames`
  - caches the result in `output/cache/`, keyed by video, game, sample rate and
    model file, so reruns and the sweep are instant
- `get_frame(video_id, t_sec, max_width=1280)`: one frame as a JPEG.
- `save_draft_labels(video_id, game_number, segments)`. All checks are in
  `guardrails.py` and run before anything is written:
  - every `class` is one of the 14
  - every `source` is `model`, `llm` or `human`
  - each segment has `end_sec > start_sec` and lies within the game bounds
    (0.05 s tolerance)
  - segments are sorted and do not overlap
  - **human segments are kept:** if a draft already exists, every segment in it
    with `source: human` must appear unchanged in the new one
  - the output path must resolve to a file inside `output/`
  - the LLM's name and prompt id, if given, are plain names (decision 16)
  - the scene model's file exists, so the draft can say what made it (this one
    is checked in `server.py`, which knows the model folder)
  - on failure nothing is written, and the result lists **every** broken rule,
    naming the segment: `segment 12 (512.0-513.5): class 'flying_kick' is
    not one of the 14 classes`
  - the file is written to a temporary name, then renamed, so a crash cannot
    leave half a file
- Input checks on all three tools: `video_id` must match
  `^[A-Za-z0-9_-]{11}$` and exist in the video cache (so a caller cannot pass a
  path), `game_number` must exist in the ground-truth file, and `t_sec` must be
  inside the video.
- Unit tests for `guardrails.py`: one test per rule, plus a valid case.
- Test the server on its own with the MCP inspector
  (`npx @modelcontextprotocol/inspector uv run python -m labeler.server`)
  before any LangGraph.

**Done when:** the inspector shows game-3 segments, a frame displays, a bad
save is refused with a clear message, and a good save writes a file that
`scene_labeler.py --labels` opens. Write down how many segments game 3
produces: it sets the LLM cost in step 5.

### 3. LangGraph graph, model only (1.5 h)
- State (a `TypedDict`): `video_id`, `game_number`, `segments`, `cursor` (index
  of the current segment), `questions_asked`, `save_result`. Each segment
  carries `start_sec`, `end_sec`, `model_label`, `mean_confidence`,
  `min_confidence`, and later `llm_label`, `llm_reason`, `context_label`,
  `context_reason`, `context_frames`, `final_label`, `source`, `needs_review`.
- `routing.py`: `after_predict(segment, threshold, never_auto_accept)` returns `"accept"` or
  `"llm"`. Unit-tested.
- Nodes: `predict` -> `next_segment` -> (`accept` | `defer`) -> back to
  `next_segment` -> `save_draft` when no segments are left. Until step 5 exists,
  the `"llm"` route goes to `defer`.
- Set `recursion_limit` explicitly when invoking the graph. LangGraph stops a
  run after a fixed number of steps to catch accidental infinite loops; this
  loop is intended and takes about 3 steps per segment.
- `mcp_client.py` starts the server as a subprocess (stdio) and wraps the three
  tool calls.

**Done when:** `uv run python -m labeler.run --game 3` writes
`output/XUkRx6CpL04_g3_draft.json` and the GUI opens it.

### 4. Evaluation, model only (1 h) **Do not skip.**
`evaluate.py` compares the model's segments (what `predict_segments` returns)
with the human labels for game 3. From step 5 it also scores the LLM's labels.

- **How time is compared:** at every 0.1 s of the game (the GUI rounded labels
  to 0.1 s when most of these were made; it now stores a time per frame). Each point takes the human label and the draft label covering it.
  Points no human label covers (there is a 0.1 s gap at 493.4-493.5 s) are
  left out.
- **Model-only accuracy**, overall and per class.
- **Segmentation ceiling:** the accuracy if every model segment were given its
  best possible single label. This is the most any second opinion can reach
  without changing segment boundaries.
- **Threshold sweep** (0.15-0.95 in steps of 0.05, plus "accept everything";
  on game 3 no segment's lowest frame confidence reaches 0.85; the highest
  is 0.80):
  for each threshold, how much game time is auto-accepted and how much of that
  is wrong. Uses the same `routing.py` functions as the graph.
- Results go to `output/eval/` as JSON plus a Markdown table.

Two honesty notes to carry into the README:
- This model-only accuracy will not equal the 39.2% in `test_metrics.json`.
  That figure used 490 frames taken from inside each labelled segment, 0.15 s
  away from its edges. This evaluation covers all game time, including the
  moments where the scene changes.
- The threshold is chosen on game 3 and reported on game 3, because game 3 is
  the only unseen game. The auto-accept error at the chosen threshold is
  therefore optimistic, and needs a second unseen video to confirm.

**Done when:** one command prints the table, and `CONFIDENCE_THRESHOLD` in
`config.py` is set from the sweep, with the reason noted beside it.

### 5. LLM second opinion (1.5 h)
- `llm.py`: `label_frame(video_id, t_sec, get_jpeg)` asks the LLM for
  `{screen, state_a, state_b, reason}` (decision 6), and
  `check_answer()` checks that answer in code and works out the class. The prompt includes the Terms, the class definitions and the whole-screen classes from
  `CLASSES.md`, read from the file at run time, not retyped. Provider and model
  id are config values; the key is read from an environment variable only.
- The `llm_opinion` node gets the segment's middle frame through `get_frame`,
  calls `label_frame`, validates the answer in code, and works out the class
  with `classes.py`.
- `routing.after_llm(segment, questions_asked, max_questions,
  use_context_agent)` returns `"accept"`, `"context"`, `"human"` or `"defer"`.
  Unit-tested, including an invalid answer. Until step 7 is
  built, `USE_CONTEXT_AGENT` is off and `"context"` is never returned.
- Cache answers in `output/cache/`, keyed by video, time, model id and a prompt
  version, so reruns and the sweep cost nothing.
- Evaluation additions: get an LLM answer for **every** segment once (cached),
  then report LLM-only accuracy, model-plus-LLM coverage and auto-accept error
  per threshold, the error rate where both agree (overall, and for
  `respawning` and `one_on_ledge`), and who is right more often when they
  disagree (this sets `DEFERRED_LABEL`).

**Done when:** a run shows segments taking all three routes, and the
evaluation table includes the LLM rows.

### 6. Human-in-the-loop (1 h)
- The `human` node calls `interrupt()` with the times, both labels, both
  confidences and the LLM's reason. The run pauses; a checkpointer
  (`InMemorySaver`) holds the state.
- `run.py`: when the graph returns an interrupt, save the frame to
  `output/review/`, print the question, read the answer, and resume with
  `Command(resume=answer)`. `1` takes the model's label, `2` the LLM's, or type
  a class name. The answer is checked against the class list in code; a typo
  asks again.
- The node sets `final_label`, `source: human`, and adds 1 to `questions_asked`.
- Keep the `human` node free of side effects before `interrupt()`: when a run
  resumes, LangGraph runs the node again from its first line.
- If time allows: swap `InMemorySaver` for `AsyncSqliteSaver`, so a run can be
  quit and picked up later at the same question.

**Done when:** a run pauses, takes an answer, resumes, stops asking at the
cap, and the draft holds `human` segments and `needs_review` segments.

### 7. Context agent (1.5 h) - only if steps 1-6 are done
- `context_agent.py`: a loop around an LLM that supports tool calls.
  1. Send the dispute: the segment's times, the model's label and confidence,
     the first LLM's label and reason, the labels of the two segments on each
     side, the segment's middle frame, and the definitions from `CLASSES.md`.
  2. The LLM either asks for a frame (`get_frame(t_sec)`) or gives its answer.
  3. For a frame request, code checks the limits from decision 8. If the call
     is allowed, code fetches the frame through the MCP client and sends it
     back; if not, it sends back an error message. Go to 2.
  4. The answer has the same fields as the first LLM's, plus `cannot_tell`.
     Code validates it and works out the class with `classes.py`.
  5. If the frame limit is reached with no answer, the result is `cannot_tell`.
- The `context_agent` node records `context_label`, `context_reason` and
  `context_frames` (the times it looked at) on the segment.
- `routing.after_context(segment, questions_asked, max_questions)` returns
  `"accept"`, `"human"` or `"defer"`. Unit-tested.
- Unit-test the limit check on its own (too many frames, a time outside the
  window, a time outside the game).
- Cache the agent's result per segment (video, times, model id, prompt
  version), including the frames it looked at.
- Check early that the chosen LLM client can receive an image as a tool
  result. If it cannot, send the frame as the next user message instead.
- Evaluation additions, at the chosen threshold: how many human questions the
  agent removes, the error rate of the labels it accepts, how often it sides
  with the model against the first LLM, and the average number of frames it
  looked at. If its accepted labels are wrong too often, leave
  `USE_CONTEXT_AGENT` off and report the numbers.

**Done when:** a run shows a disputed segment settled by the agent with the
frames it chose recorded in the draft, an out-of-window frame request is
refused, and the evaluation table has the with-agent and without-agent rows.

### 8. README (1 h)
For an outside reader: the problem (the data bottleneck and the 48.3% held-out
score), the diagram, who does what, the guardrails and why they are in code,
the measured game-3 results with the two honesty notes, the limits (below),
and next steps. Every number comes from a file in `output/eval/`.

## Results so far (game 3, measured 2026-11-24)

**Stale since 2026-11-25:** the GAME! screen was relabelled from `non_gameplay`
to `respawning` in the ground truth (4.05 s of game 3). Model-only re-measured
on 2026-11-26 against the new labels: 36.9% accuracy, ceiling 81.3% at 2 fps
and 88.2% at 4 fps; `respawning` precision 28.6% (was 20.6%); 37.5% at the
sampled frames (was 36.3%); at threshold 0.40 still 11 segments accepted, 5.4%
wrong.
**Also history since 2026-11-30:** step 2's text says a game's bounds and
`game_number` come from the ground-truth file. Decision 22 added the label
skeleton as a second source.
**Also stale since 2026-11-30:** every "accepted" figure in this section was
measured under the accept rule of the time (threshold 0.40, `respawning` and
`one_on_ledge` never accepted on the model's word, agreement accepted on every
class). Decision 21 replaced that rule, and the build steps above that name
`CONFIDENCE_THRESHOLD`, `NEVER_AUTO_ACCEPT` or the old routing signatures are
history.
The LLM numbers below are from the old labels and old prompt and are not
re-measured. The model was trained on the old labels.

Full tables are in `output/eval/`. Running
`uv run python -m labeler.evaluate --game 3` today gives the same accuracy
tables against the current labels, but a different threshold sweep (no class
is left out of it any more), and it overwrites the saved report.

- Model-only accuracy over all game time: **35.7%** (36.3% at the 419 sampled
  frames; `test_metrics.json` reports 39.2% on 490 frames taken from inside
  segments).
- Segmentation ceiling at 2 frames per second: **81.3%**. At 4 frames per
  second it is 88.2% (re-measured 2026-11-26; the earlier report read 88.3% and
  was overwritten), with 421 segments instead of 218 (twice the LLM calls).
  Sampling stays at 2 for now; revisit after step 5 shows the LLM's cost.
- Threshold **0.40**: the model alone is trusted for 11 of 218 segments, 15.0%
  of game time, 5.4% of it wrong. 25 of those 31 seconds are the opening
  non-gameplay screen. The other 207 segments need a second opinion. The
  threshold was chosen and measured on the same game, so 5.4% is optimistic,
  and it rests on 11 segments.
- The never-auto-accept rule holds up: `one_on_ledge` predictions are right
  9.0% of the time and `respawning` 20.6%.

### With the first-opinion LLM (measured 2026-11-24)

Two models were measured on the same 218 segments, with the class definitions
as they stood on 2026-11-24. One sentence was added to `non_gameplay` in
`CLASSES.md` on 2026-11-25 (the countdown before GO!); the prompt is built from
that file, so these numbers are from before that sentence and have not been
re-measured with it. Reports:
`output/eval/XUkRx6CpL04_g3_2fps_llm_<model>_v1_1ac4020f.md`. The last part
of the name identifies the prompt, so a run with changed definitions writes a
new report beside these and never replaces them
(`uv run python -m labeler.evaluate --game 3 --llm-model <model>`).

| Measure | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
|---|---|---|
| LLM-only accuracy, all game time (model alone: 35.7%; ceiling: 81.3%) | **69.2%** | 50.5% |
| Answers that failed the code checks | 0 of 218 | 0 of 218 |
| Segments flagged as a finishing-blow zoom | 5 | 17 |
| Model and LLM agree: time, and share of it wrong | 84.1 s, 20.8% | 63.2 s, 22.6% |
| ...of which `one_on_ledge` | 6.0 s, 61.7% wrong | 6.0 s, 61.7% wrong |
| ...of which `respawning` | 11.0 s, 40.9% wrong | never agreed |
| They disagree: time; LLM right / model right / neither | 120.0 s; 78.1 / 6.1 / 35.8 s | 133.4 s; 56.6 / 23.0 / 53.8 s |
| At threshold 0.40: segments accepted without a human | 61 of 218 (11 model alone + 50 agreed) | 46 of 218 (11 + 35) |
| ...share of game time accepted, and share of it wrong | 41.2%, 21.7% | 32.4%, 22.2% |
| ...segments left for the human | 157 | 172 |

What this says:

- **The LLM is much better than the small model**, and `gemini-4-hydrogen` is
  much better than `gemini-3.5-flash-lite`. On disagreements hydrogen matches
  the human for 78.1 s against the model's 6.1 s, so `DEFERRED_LABEL` is `llm`.
- **Agreement is a weak reason to accept.** About a fifth of the agreed time
  is wrong with either LLM, and `one_on_ledge` and `respawning` are worse.
  Without the LLM, 15.0% of time was accepted with 5.4% wrong; with it, 41.2%
  with 21.7% wrong. Decision 7 (agree -> accept) should be revisited. (It was, on
  2026-11-30: decision 21.)
- Part of every error above is the segment boundaries, not the label: errors
  are counted by time, and 18.7% of game time cannot be right with these
  segments whatever label they get.
- Whether the zoom flags are right was not measured (the human labels have no
  zoom class).
- The hydrogen run made 213 calls and used 476,055 input tokens and 273,263
  output tokens (which includes the model's thinking). These counts are from
  the run's printed output, not from a saved file; 5 of the 218 answers were
  already cached, so a full game uses slightly more.

## Cut lines (if time runs short)

- After step 4: a working MCP server, a graph, and measured model-only results.
  This is the minimum demo.
- After step 5: the first LLM is added and measured. Describe the human step
  and the context agent as designed.
- After step 6: the full loop with a human. Describe the context agent as the
  next step.
- Always leave an hour for the README (step 8). A short README with real
  numbers matters more than step 7.

## Known limits (say them plainly)

- **The labelling GUI can correct a draft, but has no review screen yet.**
  Since 2026-11-27 (checked at RunItBack commit `eeb1175`) it edits loaded segments,
  keeps the extra fields on save and marks what a person decides as
  `source: human`. It cannot yet jump between `needs_review` segments, mark
  one as reviewed, or show the model's and LLM's labels (`docs/DRAFT_FORMAT.md`).
  Correcting a real draft in it has not been tried from this repo.
- **A second run on the same game is refused once a person has answered.**
  The save check will not let a later run change or drop a `source: human`
  segment, and a new run does not yet read the earlier answers back in. The
  refusal comes at the end, after the new run's questions have been asked, so
  those answers are lost. To run again, move the old draft aside first. Next step: a tool to load a
  draft, so a run reuses the answers already given and asks only new questions.
- **The human sees one question at a time in the terminal**, with the frame
  saved to `output/review/` to open. The paused state is held in memory, so
  quitting mid-run loses the answers given so far.
- One video, one unseen game. Every result is from game 3 alone, and from
  before the move to 14 classes: the LLM's new answer format, and how well it
  tells `pre_game`, `game_end` and `finishing_blow` from one frame, have not
  been measured. The game-3 hand labels do not contain those three classes yet.
- The first LLM sees one frame per segment. Only the context agent looks at
  neighbouring frames, and only for disputed segments, up to 4 frames.
- The two LLMs are coordinated by fixed code. They do not talk to each other.
- A segment's label is checked at its middle frame only; a segment that mixes
  two scenes gets one label.

## Out of scope for the first demo (these are "next")
- A full audit log (beyond `source` per segment)
- **Running on videos with no hand labels** (the real use):
  - game bounds for a video with no ground-truth file: built 2026-11-30 from
    RunItBack's label skeleton (decision 22), which replaced the earlier idea
    of treating the whole video as one game
  - an optional start and end time, to run on a short stretch and limit LLM cost
  - a demo run on a few minutes of a second video, with no accuracy claimed
  - a routine for hand-checking a sample of each new draft, since a new
    video's draft has no measured accuracy
- A review screen in RunItBack's GUI (editing a draft and keeping its fields
  was done there on 2026-11-27; what is left is in `docs/DRAFT_FORMAT.md`)
- The retraining loop: label a new video -> retrain -> better pre-labels
- Making it general-purpose (pluggable classes, labellers and grouping key).
  Only `classes.py`, `CLASSES.md`, the model files and the "game" grouping are
  specific to Smash; keep it that way while building
- A web review UI, or community reviewers

## After the first demo (order agreed with RunItBack, 2026-11-27 to 29)

RunItBack's own plan is in its `docs/DEVELOPMENT.md`, "Labelling loop". The
principle both repos follow: detection and models *propose*, a person
*confirms*, and code *refuses* anything unconfirmed.

| Step | Where | State on 2026-11-30 |
|---|---|---|
| Label editing in RunItBack's tool; `source: human` on what a person decides | RunItBack | Done |
| Three new classes in the tool, training and inference | RunItBack | Done |
| 14 classes here: class list, LLM answer format, save check | Here | Done (decision 17). Measured on the two gold games (below) |
| Gold-game guards | Both | Done (decision 19; RunItBack refuses gold files in training) |
| Threshold chosen on one game, checked on another | Here | Done (decision 20), and run on the two gold games |
| Relabel `XUkRx6CpL04` with the three new classes | RunItBack, owner approves the times | Done |
| Retrain: a 14-class model | RunItBack | Done: one trained on games 1-2, one on all three. Neither is deployed |
| Hand-label game 1 of two gold videos, blind | Owner | Done: `g5T1i-l9rrY` and `QgVHJs1CWU0` |
| **First unseen-video results** on the two gold games: draft both, choose the threshold on one, check it on the other | Here | Done 2026-11-30 (results below). 526 LLM calls |
| Decide from those numbers: the threshold, whether "model and LLM agree -> accept" is safe enough, and whether drafts save enough time to build the rest | Owner | Threshold and agreement decided (decision 21). The last is open |
| Game bounds, the skeleton file, the review screen with spot checks | RunItBack | After the gold results |
| Read game bounds from a skeleton | Here | Built 2026-11-30 (decision 22). Tried on RunItBack's three skeletons (one was refused for a role mismatch until RunItBack remade it, see decision 22); no draft of a new video has been made or reviewed yet |
| Mark a random sample of accepted segments `spot_check` | Here | Not built |
| Draft training videos, reviewed in RunItBack's tool | Both | Last |

### Gold results (measured 2026-11-30)

Game 1 of `g5T1i-l9rrY` (A) and of `QgVHJs1CWU0` (B), 2 frames per second,
every 0.1 s of game time. Scene model `2026-11-29_14class-g3-midval-sqrt`
(trained on `XUkRx6CpL04` games 1-2); LLM `gemini-4-hydrogen`, prompt
`v2_9fc4f7cf`. The reports are in `output/eval/` (not committed).

| Measure | A | B |
|---|---|---|
| Model only, all game time | 52.0% | 51.3% |
| Model only, leaving out points within 0.1 s of a hand label's edge | 58.4% | 58.0% |
| LLM only | 62.1% | 62.9% |
| Segmentation ceiling | 76.5% | 77.9% |
| Model and LLM agree: share of game time, share of it wrong | 46.6%, 25.2% | 53.6%, 24.3% |
| Disagree: model right / LLM right / neither | 31.6 s / 50.3 s / 16.6 s | 30.5 s / 63.3 s / 37.7 s |

- No threshold meets the 10% rule on either game, so nothing is accepted on
  the model's word alone.
- Agree-classes chosen on A: `non_gameplay`, `respawning`; on B they accept
  9.2% of game time with 1.9% wrong. Chosen on B: those two, `one_on_ledge`
  and `pre_game`; on A they accept 11.8% with 5.0% wrong.
- The LLM never answered `game_end` (the 2 segments whose middle frame fell
  inside `game_end` were both called gameplay). Not fixed, not re-measured.
- The model over-predicts `pre_game`: 8.0 s against 0.1 s true on A, 30.0 s
  against 3.6 s on B.
- The all-games model (`2026-11-30_14class-all-games-sqrt`), model only:
  49.8% on A and 40.7% on B, lower than the two-game model on both. Seeded
  retrains (scored later on 2026-11-30, model only, same method) showed that
  gap is within seed noise:

  | Run | A, all time | A, away from edges | B, all time | B, away from edges |
  |---|---|---|---|---|
  | two-game recipe, unseeded (the labeller's model) | 52.0% | 58.4% | 51.3% | 58.0% |
  | two-game recipe, seed 1 (`dbb74a78`) | 51.4% | 55.7% | 51.7% | 54.9% |
  | two-game recipe, seed 2 (`fdde8c59`) | 49.1% | 54.0% | 47.0% | 50.3% |
  | all-games recipe, unseeded | 49.8% | 56.5% | 40.7% | 44.8% |
  | all-games recipe, seed 1 (`d228e9fb`) | 50.2% | 54.9% | 54.9% | 60.4% |
  | all-games recipe, seed 2 (`6fad84a3`) | 51.3% | 56.1% | 48.6% | 52.1% |

  The same all-games recipe ranges over 14 points on B. The two recipes
  cannot be ranked from these runs, and game-3 test accuracy (37.1%, 43.6%
  and 55.0% for the three two-game runs, as RunItBack reported) does not
  track the gold score. Recall was steady in all six runs for
  `non_gameplay` (86-99%) and `respawning` (67-72%). Precision was less
  steady: 83-100% for `non_gameplay` and 53-97% for `respawning`.
  `one_on_ledge` recall ranged from 4% to 71%. In the four seeded runs,
  `game_end` recall fell to 48% / 41% in one against 94% / 100% in the
  other three. No
  accept rule was changed from these numbers.
- On game 3 of `XUkRx6CpL04`, against the relabelled ground truth, model
  only: the two-game 14-class model scores 44.4%; `heldout_g3` scores 34.2%,
  and its 0.40 threshold now accepts time that is 11.8% wrong.
- The run made 526 calls: 1,394,952 input tokens and 988,685 output tokens
  (from the run's printed output).

Decided from these numbers on 2026-11-30 (decision 21): agreement is accepted
only on `non_gameplay` and `respawning` for this model, the accept rule is
recorded per model, and `heldout_g3` loses its 0.40 threshold. Not decided: a
fix for `game_end`. The two frames the LLM saw show a KO blast and no GAME!
text, so new wording alone may not be enough. The definition was reworded in
RunItBack commit `20ce250` to say the text fades early (prompt now
`v2_d854a784`); the LLM has not been asked with it.

Agreed with RunItBack for the later steps, not built here yet:
- **Spot checks.** This pipeline marks a seeded random sample of accepted
  segments `spot_check: true` and records the seed and rate in `produced_by`.
  The review screen sets each to `"confirmed"` or `"corrected"`. `"corrected"`
  means the class was wrong; a boundary-only fix is `"confirmed"`. The verdict
  is never guessed from `source`.
- **Route on the LLM's answer, not the model's confidence**, if the gold
  numbers support it. They do not: the LLM alone scores 62.1% and 62.9% on
  the gold games, so this is dropped for now. On game 3 the second model's confidence was a poor
  guide (at 0.40 it accepted 8 segments, 4.5 s, and 44.4% of that time was wrong).
- **A community web labeller** is planned as a separate repo. It labels from
  nothing and does not use this pipeline.
