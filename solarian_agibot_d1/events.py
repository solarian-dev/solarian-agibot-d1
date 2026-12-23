"""Events the D1's modules emit beyond :class:`~solarian_agibot.event.AgibotEvent`."""

from solarian.core.event import EventType


class D1Event(EventType):
    """What the D1's modules emit, with ``data``:

    - ``POSTURE_REFUSED``: the base did not send a ``STAND_UP``,
      ``LIE_DOWN`` or ``LOCK``, with ``posture`` (``stand_up``, ``lie_down``
      or ``lock``) and ``why``, as :meth:`D1Bridge.posture` gives it:
      ``remote`` (the remote has the dog), ``taking``, ``moving``, ``not
      standing`` (a lock), ``read only``, ``closing``, ``link``,
      ``gap``, ``unknown``, ``hand_over``, ``battery``, ``overspeed``, ``braking``, ``no control`` or ``not sent``.
      D1PostureSkill ends as sent either way: a skill cannot read what the
      module did. From the base.
    """

    # 165 was HAND_SIGN (now solarian-hand-signs' event 180): do not reuse.
    #: Clear of AgibotEvent's 160s and solarian-voice's 170s.
    POSTURE_REFUSED = 166
    #: A tracked request's observed outcome (request_id, command, ok, why).
    BASE_RESULT = 167
