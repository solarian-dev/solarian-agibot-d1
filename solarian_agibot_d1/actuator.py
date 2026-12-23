"""The D1's base axes, as Solarian actuators on the D1 bus."""

from solarian_agibot_d1.bus import D1Bus
from solarian_agibot_d1.common.actuator import AgibotBaseAxis


class D1BaseAxis(AgibotBaseAxis):
    """One axis of the base's planar pose (m, or rad for yaw), commanded by speed."""

    bus_class = D1Bus
