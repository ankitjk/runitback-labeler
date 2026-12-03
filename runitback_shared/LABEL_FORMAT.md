# Label format 1

The file format for labelled video, and the rules every tool that edits it must
follow. Three tools read and write these files and cannot share code:

| Tool | Language | Runs the cases with |
|---|---|---|
| `tools/scene_labeler.py` (desktop, edits in `tools/label_segments.py`) | Python | `tests/test_label_format.py` |
| runitback-labeler (drafts labels with a model and an LLM) | Python | its own runner, on a checksummed copy of `cases/` (round trips; it makes no edits) |
| the web labeller (community labelling in a browser) | JavaScript | `test/label_format.test.ts` in the runitback-web-labeler repo (`npm test`), on a checksummed copy |

So the rules are fixed here as **cases stored as data files** (`cases/`), and
each tool runs all of them. A tool passes when every case passes. To change a
rule, change or add a case here first, then every tool.

## The file

One JSON file per video. Times are seconds from the video's start, stored to 4
decimals (0.1 ms), which identifies a frame exactly: frame = round(time × fps).
Identifying the frame is the rule, not the last digit: at 59.94 fps, frame 21
is 0.35035s, which Python rounds to 0.3503 and a naive JavaScript rounding to
0.3504, and both give back frame 21.

```json
{
  "video_id": "XUkRx6CpL04",
  "video_path": ".video_cache/XUkRx6CpL04.mp4",
  "format": 1,
  "role": "training",
  "games": [
    {
      "game_number": 1,
      "stage": "unknown",
      "start_sec": 0.0,
      "end_sec": 204.0,
      "labels": [
        {"start_sec": 0.0, "end_sec": 18.3667, "class": "non_gameplay", "source": "human"}
      ]
    }
  ]
}
```

- **File:** `video_id` (equals the file name, case included), `video_path`,
  `games`. Optional: `format` (1; absent in legacy files), `role` (`training`
  or `gold`), and the video it was labelled on, `fps`, `duration_sec`,
  `resolution` ([width, height]).
- **Game:** `game_number`, `start_sec`, `end_sec`, `labels`. Games are
  contiguous and do not overlap. A game's labels cover `[start_sec, end_sec)`.
  Each of the schema's `group_fields` is stored on the game under its `id`
  (RunItBack: `stage`, `character_p1` and `character_p2`, each `"unknown"`
  when not set); absent means its default.
- **Segment:** `start_sec`, `end_sec`, `class`, covering `[start_sec, end_sec)`.
  `source: "human"` marks a segment a person decided. Oldest files use
  `scene_class` for `class`; read it, write `class`.
- **Unknown fields are kept** at all three levels, through load and save, by
  every tool. Drafts carry `needs_review`, `model_label`, `llm_label`,
  `spot_check` and others on segments, and `status`, `bounds_confirmed`,
  `produced_by` and others on games. A tool that drops them breaks the review
  that comes after it.
- **Written by the web labeller on each game it edits** (decided 2026-11-30):
  - `mode`: `"local"` (a downloaded video opened in the page: frame-exact) or
    `"youtube"` (the embedded player: times approximate). `"youtube"` if any
    segment of the game was made or moved in YouTube mode, since then its
    times cannot all be trusted to the frame.
  - `labelled_by`: a list of handles, in the order each person first edited
    the game, without repeats. A handle is never an email or real name: the
    files are public. On the public page (sign-in with Discord, since
    2026-12-03) it is a code the web labeller's receiving program makes from
    the labeller's Discord account with a secret key, such as `rib-4k7q2m9xab`:
    the same for the same account, and not traceable to the person from
    anything public. On a page run locally it is a name the person typed. A
    list, not the latest editor, so a game can always be traced to everyone
    who labelled it.
  - `youtube_quality` (YouTube-mode games only): the lowest quality the player
    showed while the game was edited, in YouTube's names (`tiny`, `small`,
    `medium`, `large`, `hd720`, `hd1080`, ...). Streams below 720p are 30 fps,
    so their times can be a frame off and small details are harder to see;
    the field lets such games be found later. Nothing reads it yet.
  - `video_path` in a file it creates: the YouTube watch URL, in both modes. A
    local path can hold the person's user name, and RunItBack's import replaces
    `video_path` with its own copy anyway. A loaded file keeps its value.
  - A file whose every game has `mode: "youtube"` may leave out `fps` and
    `resolution` (the embedded player does not report them); `duration_sec`
    is still written. RunItBack's import compares the fields that are present.
- **Numbers are never re-rounded on load.** A tool rounds only the times its
  own edits create. Older files hold times like `437.1166666666667`, and they
  load and save unchanged.
- No two segments of a game overlap. Gaps (unlabelled time) are allowed and are
  not trained on. A segment may start up to 0.05s before its game's `start_sec`.

## The edits

Every edit takes a game's segment list and returns a new one, sorted by start,
or is **refused** (nothing changes, and the tool says why). No edit leaves an
overlap.

| Edit | Case `op` | Rule |
|---|---|---|
| Label a span | `label` (`start`, `end`, `class`) | Replaces whatever covered the span. A segment crossing an edge is trimmed and keeps all its fields, `source` included. A longer segment is cut around it. Covering exactly one whole segment relabels that segment: `source` becomes `"human"`, every other field is kept. Covering several makes one new segment. |
| Change a class | `set_class` (`at`, `class`) | `source` becomes `"human"`; every other field is kept. |
| Cut | `cut` (`at`) | Two pieces, each keeping the class and every field, `source` unchanged. |
| Move an edge | `move_edge` (`at`, `edge`: `start`/`end`, `to`) | The segment sharing that edge moves with it. Both become `source: "human"`. |
| Delete | `delete` (`at`) | The time becomes unlabelled. |

- `at` picks the segment covering that time: `start_sec <= at < end_sec`.
- **Joining:** after `label` or `set_class`, the changed segment joins a
  touching segment of the same class, but only if neither carries a field other
  than `source: "human"`. A draft segment keeps its identity until reviewed.
- **No edit changes** `needs_review` or `spot_check`.
- **Refused:** an empty span; labelling time one segment already covers with
  that class; changing a class to the same class; a cut not strictly inside the
  segment; an edge move that would empty the neighbour or run into another
  segment.

## Cases

`cases/edits/*.json`:

```json
{
  "rule": "what the case checks, in one sentence",
  "before": [segments],
  "edit": {"op": "label", "start": 1.0, "end": 2.0, "class": "both_grounded"},
  "after": [segments]
}
```

A refused edit has `"refused": true` and no `after`.

`cases/roundtrip/*.json`: `{"rule", "file", "saved"}`. Load `file`, save it, and
compare with `saved`, or with `file` itself when `saved` is absent.

`cases/import/*.json`: the checks RunItBack makes before it imports a file
(`tools/import_labels.py`), against RunItBack's schema:

```json
{
  "rule": "...",
  "import_as": "training",
  "file_name": "abcDEF12345.json",
  "video": {"fps": 60.0, "duration_sec": 120.0, "resolution": [1920, 1080]},
  "benchmark_video_ids": ["abcDEF12345"],
  "group_fields": [{"id": "stage", "default": "unknown", "required": true, "values": [{"id": "unknown"}]}],
  "file": {label file},
  "refused": ["fps_mismatch"],
  "gold_games_counted": [1, 2]
}
```

`video` is RunItBack's copy of the video. `benchmark_video_ids`, when present, are
the ids of the videos RunItBack is measured on (none when absent); a runner
passes them to the check. `group_fields`, when present, are the per-game fields
to check the file's games against, in the schema's shape (none are checked when
absent): a value the field does not list is refused, and so is a required field
missing or at its default in a game that has labels. `refused` is the set of problem codes
the file must get, every one, not just the first; empty means it is imported.
`gold_games_counted`, when present, lists the games that count as gold. The
codes and what each refuses are listed at the top of `tools/import_labels.py`.
The web labeller can run these to warn before a file is sent.

**A runner** applies each case and compares the result with the expected value
**structurally**: key order is ignored, and numbers are equal within 1e-6.
After an edit it also checks that no two segments overlap.
`tests/test_label_format.py` is the reference runner.

## Schemas

A labelling tool learns the classes from a schema file, so no class is written
in its code. `schemas/runitback.json` is RunItBack's, generated by
`tools/make_label_schema.py` from `tools/label_segments.py` (class order,
keys, colours, stages), `docs/SCENE_CLASSES.md` (definitions) and
`schemas/runitback/examples.json` (example frames, which sit beside it). Do not
edit it by hand; the tests fail when it is out of date. Example frames are
broadcast stills in a public repo, so each is approved by the owner before it is
listed.

**The schema's path is a published address.** The web labeller is RunItBack's
own (since 2026-12-02; before that it was general-purpose) and loads
`schemas/runitback.json` and the example frames beside it from this repo's
`main` branch each time labelling starts. Moving or renaming either breaks the
labelling page, and a change merged to `main` reaches labellers at once.

- `schema_format` (1), `project`, `description`.
- `group_name`: what a group of labels is called in the tool (`"game"`; the file
  still calls the list `games`).
- `classes`, in key order: `id` (the value of a segment's `class`), `key` (one
  keyboard character), `color` (`#RRGGBB`), `definition` (Markdown), and
  `examples`: a list, possibly empty, of `{image, caption, credit}`, where
  `image` is a path relative to the schema file.
- `group_fields`: values set once per group (game), not per segment. Each has
  `id` (the game's field name), `name`, `key` (one keyboard character, not
  used by a class), `default`, `values` (`{id, name}`, the default
  included), and optionally `required` (true or absent). A required field must
  be set to something other than its default on every group that has labels: a
  tool does not call a file complete, and RunItBack does not import it, until
  then. A group with no labels is not checked. RunItBack has three: `stage`, and `character_p1` and
  `character_p2`, each player's character from the roster in
  `data/characters.json`. Player 1 is the left HUD and player 2 the right. The
  characters are a record of which characters have labelled games
  (`tools/label_coverage.py`), not a training input, and only singles sets are
  labelled. All three are required. The stage's values end with `other`, for
  a stage outside the list, so a labeller is never made to pick a wrong one;
  `unknown` means not set. A game where a field was never set has no such key;
  read that as the field's default.
- `guide`: Markdown shown beside the definitions: terms, and how to choose a
  class when several apply.

## Videos not to label

`schemas/runitback/videos.json` lists the videos that must not be labelled as
training data, so a labeller is stopped before the work, not at the import. It
is generated by `tools/make_video_list.py` and the tests fail when it is out of
date. Like the schema, **its path is a published address** that the web
labeller reads from `main`.

- `list_format` (1), `project`, `description`.
- `reasons`: each reason's id and a sentence to show the labeller, in the
  order to show them.
- `videos`, sorted by id: `{video_id, reasons}`, where `reasons` is one or more
  of:
  - `gold`: the video has a file in `gold_labels/`. Never trained on.
  - `labelled`: the video has a file in `raw_labels/`.
  - `benchmark`: RunItBack's stock-loss benchmark or game-detection tests
    measure it on this video. Stock-loss detection uses the scene classifier's
    `respawning` prediction, so training on such a video would inflate the
    benchmark. The import refuses it as training (`benchmark_video`); it may be
    gold.

**The reason ids are fixed.** The web labeller's code names `gold` and
`benchmark` (a gold file may still be opened for a video listed only for those
reasons, which is how the owner labels gold in the page), so neither is renamed
without changing the web labeller first. A new reason may be added: a tool
treats an id it does not know as blocking.

The list holds only what is in this repo. A video someone has sent but the
owner has not imported is not on it; the web labeller's receiver knows those.
A video on the list may still be labelled by the owner in the desktop tool.

## Not covered yet

- Comparing two label files (agreement between labellers): the method is in
  `docs/DEVELOPMENT.md` ("Comparing two label files"), with one pinned case.
