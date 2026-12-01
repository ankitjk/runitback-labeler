import itertools

import pytest

from labeler import config
from labeler.classes import CLASSES, GAMEPLAY, PLAYER_STATES, SCREENS, WHOLE_SCREEN_CLASSES, scene_from_states


def test_there_are_14_classes():
    assert len(CLASSES) == 14
    assert len(set(CLASSES)) == 14
    assert set(WHOLE_SCREEN_CLASSES) <= set(CLASSES)


@pytest.mark.parametrize(
    "state_a, state_b, expected",
    [
        # The worked examples in the class definitions (runitback_shared/SCENE_CLASSES.md)
        ("offstage", "on_ledge", "one_offstage"),
        ("offstage", "airborne", "one_offstage"),
        ("offstage", "offstage", "both_offstage"),
        ("on_ledge", "knocked_down", "one_on_ledge"),
        # One case per class
        ("grounded", "grounded", "both_grounded"),
        ("airborne", "grounded", "one_airborne"),
        ("airborne", "airborne", "both_airborne"),
        ("on_ledge", "on_ledge", "both_on_ledge"),
        ("knocked_down", "grounded", "one_knocked_down"),
        ("knocked_down", "airborne", "one_knocked_down"),
        ("knocked_down", "knocked_down", "both_knocked_down"),
        # Respawning is one class whether one or both players are respawning
        ("respawning", "offstage", "respawning"),
        ("respawning", "respawning", "respawning"),
    ],
)
def test_ranking(state_a, state_b, expected):
    assert scene_from_states(GAMEPLAY, state_a, state_b) == expected
    assert scene_from_states(GAMEPLAY, state_b, state_a) == expected


@pytest.mark.parametrize("screen", WHOLE_SCREEN_CLASSES)
def test_a_whole_screen_class_overrides_the_player_states(screen):
    assert scene_from_states(screen) == screen
    assert scene_from_states(screen, "respawning", "nonsense") == screen


@pytest.mark.parametrize("bad", ["both_grounded", "respawning", "menu", "", None, True])
def test_an_unknown_screen_is_refused(bad):
    # A player-state class is not a screen: it has to be worked out from the two states.
    with pytest.raises(ValueError):
        scene_from_states(bad, "grounded", "grounded")


def test_every_pair_of_states_gives_a_real_class():
    for a, b in itertools.product(PLAYER_STATES, repeat=2):
        assert scene_from_states(GAMEPLAY, a, b) in CLASSES


def test_every_class_can_be_reached():
    reached = {scene_from_states(GAMEPLAY, a, b) for a, b in itertools.product(PLAYER_STATES, repeat=2)}
    reached |= {scene_from_states(screen) for screen in SCREENS if screen != GAMEPLAY}
    assert reached == set(CLASSES)


@pytest.mark.parametrize("bad", ["flying", "", None, "Offstage"])
def test_unknown_state_is_refused(bad):
    with pytest.raises(ValueError):
        scene_from_states(GAMEPLAY, bad, "grounded")


def test_every_recorded_accept_rule_names_real_classes():
    for rule in config.ACCEPT_RULE_BY_MODEL.values():
        assert rule.never_alone <= set(CLASSES) and rule.agree_classes <= set(CLASSES)


def test_the_recorded_rules_are_the_measured_ones():
    midval = config.accept_rule(config.G3_MIDVAL_SHA256)
    assert midval.threshold is None and midval.agree_classes == {"non_gameplay", "respawning"}
    # heldout_g3 lost its threshold, and an unknown model has no rule: both accept nothing.
    for sha in (config.HELDOUT_G3_SHA256, "some unknown model", None):
        assert config.accept_rule(sha) == config.AcceptRule()
