"""
solarian-agibot-d1

Agibot D1 Ultra quadruped for Solarian: the walking base module and the
bridge that drives the real robot over ``dog_task``'s L1 protocol (JSON over
UDP), from the computer on the robot's Wi-Fi.
"""

__version__ = "0.2.0"

from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
#: The body for run-robot --sim, with the base_x, base_y and base_yaw joints
#: the base's axes drive and a forward-looking ``camera`` site.
D1_BODY_MJCF = str(ASSETS / "d1_body.xml")
