"""What an Agibot robot plugin needs under its modules, copied from solarian-agibot-a3.

``bridge`` (one bridge and one robot lock per process, the periodic thread,
odometry, the twist stream), ``bus`` and ``actuator`` (the base's planar
axes) and ``operator`` (a person taking the robot over and handing it back).

The A3 and X2 plugins keep their own copies; a fix to one may apply to the others.
This one matches the A3's ``bridge`` and ``operator`` but for two changes that
fit the A3 as is: ``OperatorWatch(robot, None)`` for a robot only
RESUME_CONTROL gives back, and the one-transport error naming
``<robot>_transport``. ``camera`` is the A3's too.

Other changes are the D1's own, and the A3's copy has yet to take them:
``PeriodicBridge`` measures its schedule (:class:`~.bridge.CycleTiming`, a
line every ``report_every_s`` and a warning for each wake ``gap_warn_s``
after the last), and after a stall it drops the slots it missed, keeping
their phase, where the A3's catches up with a burst of cycles. TwistStream accepts an enqueue time so a stalled
cycle cannot give an old command a new lease.
"""
