# Scene classes

The definitions of the 14 scene classes are RunItBack's. This repo holds an
exact copy:

**[runitback_shared/SCENE_CLASSES.md](runitback_shared/SCENE_CLASSES.md)**

It is copied from RunItBack's `docs/SCENE_CLASSES.md` by
`scripts/sync_from_runitback.py`, which records the RunItBack commit and the
file's hash in `runitback_shared/SOURCE.json`. Never edit the copy: change the
master in RunItBack, then run the script. Do not reword what a definition
means anywhere; if something is ambiguous, ask the owner. A test fails if the copy no longer
matches its hash, and another if the class list in `labeler/classes.py`
differs from RunItBack's schema (`runitback_shared/schema.json`).

The LLM prompt is built from three of the copy's sections by name: "Terms",
"Classes" and "Whole-screen classes". Renaming one in RunItBack breaks the
prompt, and a test says so.

## For this labeller

- The LLM answers in the definitions' order of checks: first which
  whole-screen class the frame is, if any, then each player's state. Code
  applies the ranking (`labeler/classes.py`). Observations come from the LLM;
  the decision comes from fixed rules, which are unit-tested.
- The LLM sees one frame. `pre_game`, `game_end` and `finishing_blow` are
  defined partly by what comes before or after (until GO! appears, until the
  wipe), so a single frame near one of those moments may not be enough to
  tell. Measured on two gold games on 2026-11-30 (see the README): the LLM
  never answered `game_end`, and the games hold too little `pre_game` and
  `finishing_blow` to say much about those. That was measured with the
  `game_end` wording before RunItBack commit `20ce250`; the LLM has not been
  asked with the current wording.
- The scene models built so far output 8 or 10 of the 14 classes (see
  `class_mapping.json` beside each model). The other classes can only come
  from the LLM or a person.
