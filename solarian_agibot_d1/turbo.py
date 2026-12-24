"""Interpret L1 LAB feedback under the bridge lock. No commands or latching of permission."""

from solarian_agibot_d1.protocol import sdk_has_control, text


# On the D1 Ultra taking control can turn rest into running without a
# manoeuvre. In the L1 definition MT_UNKNOWN means no trick, unlike MT_NULL
# or an absent field. The pair under SDK still needs field verification.
# https://github.com/zsibot/genisom_L1_sdk/blob/main/include/zsibot_sdk/zsibot_define.h
MAX_GAP_S = .20
SETTLE_S = .50


def activity(feedback):
    """A running baseline or a missing identifier cannot acknowledge a trick."""
    return (text(feedback.get("motion_mode")) == "running"
            and text(feedback.get("motion_type")) in (
                "jump", "forward_jump", "back_flip", "backflip", "greet", "two_leg_stand",
                "unloading_squat", "crawl_forward", "1", "2", "3", "4", "5", "8", "9"))


def on_two_legs(feedback):
    return activity(feedback) and text(feedback.get("motion_type")) in ("two_leg_stand", "5")


def switched_on(feedback):
    """Whether the robot says that Turbo is on, or None if it says neither."""
    motion, kind = text(feedback.get("motion_mode")), text(feedback.get("motion_type"))
    if motion == kind == "forbid":
        return False
    return True if motion in ("rest", "running") and kind == "unknown" else None


def fields(feedback):
    owner = "sdk" if sdk_has_control(feedback) else text(feedback.get("function"))
    return (owner, text(feedback.get("control_mode")), text(feedback.get("motion_mode")),
            text(feedback.get("motion_type")))


class TurboMonitor:
    """Only learn a running baseline across our own stationary transfer from the remote."""

    #: Take ``running`` with no trick named, on a still dog under the SDK, for rest at any time. Only for
    #: a robot where a person checked that Turbo reads so. Tricks and walks end the learned baseline.
    idle_verified = False

    def __init__(self):
        self.reset()

    def reset(self):
        self._key = None
        self._last = self._since = self._transfer = None
        self._state = "unknown"

    def taking(self, now):
        if self.status(now) == "remote_rest" and self._key[1] == "rl":
            self._transfer = now
        else:
            self.reset()

    def status(self, now):
        if self._last is None or not 0 <= now - self._last < MAX_GAP_S:
            return "unknown"
        return self._state

    def observe(self, feedback, stamp, quiet):
        if self._last is not None and not 0 <= stamp - self._last < MAX_GAP_S:
            self.reset()
        key = fields(feedback)
        owner, posture, motion, kind = key
        if self._key != key:
            if self._key is not None and self._key[0] == "sdk" and owner != "sdk":
                self._transfer = None
            self._since = stamp
        self._key, self._last = key, stamp
        self._state = "unknown"
        if owner not in ("remote", "sdk") or posture not in ("init", "rl", "stay"):
            self.reset()
            return
        if motion == kind == "forbid":
            self._state = "off"
        elif activity(feedback):
            self._state = "activity"
        elif quiet and kind == "unknown" and motion in ("rest", "running"):
            # Allow the few initial SDK/rest packets only during the handoff.
            if self._transfer is not None and (
                    posture != "rl" or (motion == "rest" and stamp - self._transfer > MAX_GAP_S)):
                self._transfer = None
            if motion == "rest":
                ready = "remote_rest" if owner == "remote" else "sdk_rest"
            elif owner == "sdk" and (self.idle_verified or (
                    self._transfer is not None and stamp > self._transfer)):
                ready = "sdk_idle"
            else:
                self.reset()
                return
            self._state = ready if stamp - self._since >= SETTLE_S else "checking"
            return
        else:
            self.reset()
            return
        self._since = stamp
        self._transfer = None

    def check(self, report, now):
        """Recheck the newest packet without crediting any unobserved time to the dwell."""
        feedback, stamp = report
        if (self._last is None or not self._last <= stamp <= now
                or fields(feedback) != self._key or self.status(now) == "unknown"):
            self.reset()
            return "unknown"
        return self._state
