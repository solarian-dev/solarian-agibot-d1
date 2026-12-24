"""The D1's action numbers clash with no other plugin's: a repeated number fails silently."""

from solarian.core.action import ActionType
from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.event import HandSignEvent

from solarian_agibot_d1.actions import D1Action

#: Reserved for this plugin; see agent/AGENTS.md.
D1_RANGE = {*range(165, 170), 182}


def numbers(cls):
    return {name: value for name, value in vars(cls).items() if isinstance(value, int) and not name.startswith("_")}


def test_the_d1_actions_stay_in_their_range():
    assert set(numbers(D1Action).values()) <= set(D1_RANGE)


def test_no_number_is_shared_with_solarian_agibot_or_solarian_voice():
    from solarian_agibot.action import AgibotAction

    others = [AgibotAction, HandSignAction]
    try:
        from solarian_voice import VoiceAction
    except ImportError:
        pass
    else:
        others.append(VoiceAction)
    ours = set(numbers(D1Action).values())
    for cls in others:
        assert not ours & set(numbers(cls).values()), cls.__name__
    assert ours.isdisjoint(set(D1_RANGE) & set(numbers(ActionType).values()))


def test_the_d1_events_stay_in_their_range_and_clash_with_no_other():
    from solarian.core.event import EventType
    from solarian_agibot.event import AgibotEvent

    from solarian_agibot_d1.events import D1Event

    ours = set(numbers(D1Event).values())
    assert ours <= set(D1_RANGE)
    others = [AgibotEvent, HandSignEvent]
    try:
        from solarian_voice import VoiceEvent
    except ImportError:
        pass
    else:
        others.append(VoiceEvent)
    for cls in others:
        assert not ours & set(numbers(cls).values()), cls.__name__
    assert ours.isdisjoint(set(numbers(EventType).values()))


def test_the_hand_signs_old_numbers_are_not_reused():
    from solarian_agibot_d1.events import D1Event

    # An old project or recording would read its hand signs as something else.
    assert 167 not in numbers(D1Action).values()
    assert 165 not in numbers(D1Event).values()
