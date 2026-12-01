"""The scene classes and the rule that turns what a frame shows into one class.

The rule is the one in RunItBack's class definitions, copied to
runitback_shared/SCENE_CLASSES.md ("How a frame is classified" and the order
of checks under "Whole-screen classes"). It lives in code so it is applied the
same way every time and can be tested.
"""

# The same 14 classes, in the same order, as RunItBack's class schema
# (runitback_shared/schema.json). A test fails if the two differ.
CLASSES = (
    "non_gameplay",
    "both_grounded",
    "one_airborne",
    "both_airborne",
    "one_offstage",
    "both_offstage",
    "one_on_ledge",
    "both_on_ledge",
    "one_knocked_down",
    "both_knocked_down",
    "respawning",
    "pre_game",
    "game_end",
    "finishing_blow",
)

# Classes that describe the whole screen, not the players. They are checked
# first and override every player state.
WHOLE_SCREEN_CLASSES = ("non_gameplay", "pre_game", "game_end", "finishing_blow")

# What the frame is, before the players are looked at: one of the whole-screen
# classes, or plain gameplay.
GAMEPLAY = "gameplay"
SCREENS = (*WHOLE_SCREEN_CLASSES, GAMEPLAY)

# Highest rank first.
PLAYER_STATES = ("respawning", "offstage", "on_ledge", "knocked_down", "airborne", "grounded")

SOURCES = ("model", "llm", "human")


def scene_from_states(screen: str, state_a: str | None = None, state_b: str | None = None) -> str:
    """Return the scene class for one frame.

    `screen` is one of SCREENS. A whole-screen class is the answer on its own;
    the player states are looked at only for plain gameplay.
    """
    if screen not in SCREENS:
        raise ValueError(f"unknown screen {screen!r}; expected one of {SCREENS}")
    if screen != GAMEPLAY:
        return screen

    for state in (state_a, state_b):
        if state not in PLAYER_STATES:
            raise ValueError(f"unknown player state {state!r}; expected one of {PLAYER_STATES}")

    top = min(state_a, state_b, key=PLAYER_STATES.index)
    if top == "respawning":
        return "respawning"
    # "grounded" is the lowest rank, so it can only be top when both are grounded.
    return f"both_{top}" if state_a == state_b else f"one_{top}"
