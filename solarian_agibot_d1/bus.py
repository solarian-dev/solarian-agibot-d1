"""
The D1's base axes, through the robot process's bridge.

The port is ``<transport>:<module>``: ``udp:base`` on the robot,
``udp_read_only:base`` to observe it, ``fake:base`` without one. Every bus
on a transport shares one :class:`~solarian_agibot_d1.bridge.D1Bridge`.
The D1 has no joint groups Solarian commands: its legs are its motion
controller's, and the base is a body twist. The height axis (id 3) only
reports: how far the dog stands, from the robot's position estimate.
Postures are D1Action codes, so a write to it is dropped.
"""

from __future__ import annotations

import time
from typing import Any, Dict

from solarian.core.data import Data, PosData

from solarian_agibot_d1.bridge import BASE_IDS, HEIGHT_ID, LYING_HEIGHT_M, REGISTRY, STANDING_HEIGHT_M
from solarian_agibot_d1.common.bus import AgibotBus

HEIGHT = "height"


def height_percent(height_m: float | None) -> float:
    """The body's height as 0 (lying) to 100 (standing); 0 before the robot reports one, as it starts lying."""
    if height_m is None:
        return 0.0
    fraction = (height_m - LYING_HEIGHT_M) / (STANDING_HEIGHT_M - LYING_HEIGHT_M)
    return 100.0 * min(1.0, max(0.0, fraction))


class D1Bus(AgibotBus):
    """Actuator bus for the D1's walking base."""

    robot = "D1"
    group_ids: dict[str, range] = {}
    base_ids = BASE_IDS

    def attach(self, transport_name: str):
        return REGISTRY.attach(transport_name)

    def detach(self, transport_name: str):
        REGISTRY.detach(transport_name)

    def joint_limits(self) -> dict[int, tuple[float, float]]:
        return {}

    def _group_of(self, actuator_id: int) -> str:
        return HEIGHT if actuator_id == HEIGHT_ID else super()._group_of(actuator_id)

    def _heights(self, component_names) -> list[str]:
        return [name for name in component_names if self._groups[name] == HEIGHT]

    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        heights = self._heights(component_names)
        rest = [name for name in component_names if name not in heights]
        values = super().read(data_type, rest, normalize) if rest else {}
        if heights:
            if data_type is not PosData:
                raise ValueError(f"{self.robot} height reports PosData only, not {data_type.__name__}")
            height_m = self.bridge.body_height
            now = time.monotonic()
            for name in heights:
                values[name] = height_percent(height_m) if normalize else (height_m or 0.0)
            self.sample_times = {**(self.sample_times if rest else {}), **{name: now for name in heights}}
        return values

    def write(self, values: Dict[str, Data], normalize: bool = True):
        rest = {name: data for name, data in values.items() if self._groups[name] != HEIGHT}
        if rest:
            super().write(rest, normalize)
