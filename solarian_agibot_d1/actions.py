"""Action types the D1's base handles beyond :class:`~solarian_agibot.action.AgibotAction`."""

from solarian.core.action import ActionType


class D1Action(ActionType):
    #: Stand the dog up from lying. Only with Solarian's control and the dog
    #: still. Optional request_id asks for BASE_RESULT on any posture. Clear of AgibotAction's 160s and solarian-voice's 170s.
    STAND_UP = 165
    #: Lay the dog down. Same conditions.
    LIE_DOWN = 166
    # 167 was HAND_SIGN (now solarian-hand-signs' action 180): do not reuse.
    #: Lock the standing dog where it is (``0x9B``): it stays up and does not
    #: walk until :attr:`STAND_UP`. Same conditions, and the dog standing.
    LOCK = 168
    #: Zero immediately and inhibit further motion until the controller
    #: acknowledges the same request after preempting the moving skill.
    VOICE_BRAKE = 169
    #: One named operator command in an explicitly enabled deployment.
    OPERATOR = 182
