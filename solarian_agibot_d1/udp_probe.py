"""What the D1 says over its L1 protocol, sending nothing but heartbeats.

    SOLARIAN_D1_HOST=<dog IP> python -m solarian_agibot_d1.udp_probe --out ~/d1-captures/state.json

Three stages, each timed:

1. ``listen``: the socket on local port 8080 sends nothing. Does the dog
   talk to a client it has not heard from?
2. ``heartbeat``: the read-only transport, which can send heartbeats only.
   Every message type that arrives, its rate, its first and last sample,
   and each ``feedback.function`` seen.
3. ``after``: the heartbeat stops; the socket listens on. Does the state
   keep coming, and for how long?

It never takes control, never sends a command or a joystick: the transport
refuses anything but a heartbeat. The capture holds the robot's serial
number; keep it out of the repository (the summary printed masks it).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import sys
import time
from typing import Any

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.transport import MAX_DATAGRAM, UdpTransport, bind_local, robot_host

#: Keys that identify the robot, masked in what is printed: those the real
#: dog sends, and any key containing "serial" or "mac".
MASKED_KEYS = {"sn", "ssid", "dev_name", "bluetooth_mac", "mac"}
MASKED_PARTS = ("serial", "mac")
#: The feedback fields that say what mode the dog is in.
MODE_FIELDS = ("function", "control_mode", "motion_mode", "motion_type")
TIMELINE_HZ = 10.0


class Recorder:
    """Every message per type, as it arrived: counts, times, first and last sample."""

    def __init__(self):
        self.types: dict[str, dict[str, Any]] = {}
        self.functions: list[tuple[float, Any]] = []
        #: Datagrams dropped, by why: another host (by address), or not JSON state.
        self.dropped: dict[str, int] = {}
        self.heartbeats_sent = 0
        self.heartbeats_failed = 0
        #: Each change of the feedback's mode fields, and the motion at TIMELINE_HZ.
        self.modes: list[tuple[float, dict[str, Any]]] = []
        self.motion: list[dict[str, Any]] = []
        self._next_motion_at = 0.0

    def drop(self, why: str) -> None:
        self.dropped[why] = self.dropped.get(why, 0) + 1

    def add(self, message: dict[str, Any], at: float) -> None:
        kind = message["type"]
        entry = self.types.setdefault(kind, {"count": 0, "first_at": at, "first": message})
        entry["count"] += 1
        entry["last_at"], entry["last"] = at, message
        if kind == "feedback":
            mode = {k: message.get(k) for k in MODE_FIELDS}
            if not self.modes or self.modes[-1][1] != mode:
                self.modes.append((at, mode))
            # ASSUMPTION: at the top, as the bridge reads it; under ``data`` too, in case.
            data = message.get("data")
            function = message.get("function", data.get("function") if isinstance(data, dict) else None)
            if not self.functions or self.functions[-1][1] != function:
                self.functions.append((at, function))
        if kind == "odom_info" and at >= self._next_motion_at:
            self._next_motion_at = at + 1.0 / TIMELINE_HZ
            imu = self.types.get("imu_info", {}).get("last", {})
            self.motion.append({
                "at": at,
                "position": message.get("position"),
                "v_body": message.get("v_body"),
                "omega_body": message.get("omega_body"),
                "rpy": imu.get("rpy"),
            })

    def summary(self, started: float) -> dict[str, Any]:
        out = {}
        for kind, e in sorted(self.types.items()):
            span = e["last_at"] - e["first_at"]
            out[kind] = {
                "count": e["count"],
                "rate_hz": round((e["count"] - 1) / span, 1) if e["count"] > 1 and span > 0 else None,
                "first_s": round(e["first_at"] - started, 3),
                "last_s": round(e["last_at"] - started, 3),
                "first": e["first"],
                "last": e["last"],
            }
        return {
            "types": out,
            "feedback_function": [(round(t - started, 3), f) for t, f in self.functions],
            "dropped": dict(self.dropped),
            "heartbeats_sent": self.heartbeats_sent,
            "heartbeats_failed": self.heartbeats_failed,
            "modes": [(round(t - started, 3), m) for t, m in self.modes],
            "motion": [{**m, "at": round(m["at"] - started, 3)} for m in self.motion],
        }


class RecordingTransport(UdpTransport):
    def __init__(self, *args, recorder: Recorder, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = recorder

    def _received(self, message, at):
        super()._received(message, at)
        self.recorder.add(message, at)

    def _send(self, message):
        try:
            super()._send(message)
        except OSError:
            self.recorder.heartbeats_failed += 1
            raise
        self.recorder.heartbeats_sent += 1


def listen(host: str, bind: tuple[str, int], seconds: float, recorder: Recorder) -> None:
    """Receive only, from ``host``: this socket sends nothing."""
    sock = bind_local(bind)
    try:
        sock.settimeout(0.1)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                datagram, (source, _) = sock.recvfrom(MAX_DATAGRAM)
            except socket.timeout:
                continue
            if source != host:
                recorder.drop(f"from {source}")
                continue
            message = protocol.decode(datagram)
            if message is None:
                recorder.drop("not JSON state")
            else:
                recorder.add(message, time.monotonic())
    finally:
        sock.close()


def is_identifying(key: str) -> bool:
    key = key.lower()
    return key in MASKED_KEYS or any(part in key for part in MASKED_PARTS)


def masked(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: ("<masked>" if is_identifying(k) else masked(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [masked(v) for v in value]
    return value


def probe(host: str, listen_s: float, heartbeat_s: float, after_s: float,
          port: int = protocol.ROBOT_PORT, bind: tuple[str, int] = ("0.0.0.0", protocol.LOCAL_PORT)) -> dict[str, Any]:
    started = time.monotonic()
    stages = {}

    quiet = Recorder()
    listen(host, bind, listen_s, quiet)
    stages["listen"] = quiet.summary(started)

    talking = Recorder()
    link = RecordingTransport(host, read_only=True, port=port, bind=bind, recorder=talking)
    link.open()
    try:
        time.sleep(heartbeat_s)
    finally:
        link.close()
    stopped_at = time.monotonic()
    stages["heartbeat"] = talking.summary(started)

    after = Recorder()
    listen(host, bind, after_s, after)
    stages["after"] = after.summary(started)
    stages["after"]["heartbeat_stopped_s"] = round(stopped_at - started, 3)
    return stages


def report(stages: dict[str, Any]) -> str:
    lines = []
    for stage, result in stages.items():
        types = result["types"]
        extra = []
        if stage == "heartbeat":
            extra.append(f"{result['heartbeats_sent']} heartbeats sent, {result['heartbeats_failed']} failed")
        if result["dropped"]:
            extra.append(f"dropped {result['dropped']}")
        suffix = f" ({'; '.join(extra)})" if extra else ""
        if not types:
            lines.append(f"{stage}: nothing arrived{suffix}")
            continue
        lines.append(f"{stage}:{suffix}")
        for kind, t in types.items():
            lines.append(f"  {kind}: {t['count']} messages, {t['rate_hz']} Hz, from {t['first_s']} s to {t['last_s']} s")
        if result["feedback_function"]:
            lines.append(f"  feedback.function over time: {result['feedback_function']}")
        for t, mode in result["modes"]:
            lines.append(f"  {t:8.2f} s  mode {mode}")
    lines.append("one sample of each type, serial number masked:")
    seen = {}
    for result in stages.values():
        for kind, t in result["types"].items():
            seen.setdefault(kind, t["first"])
    for kind, sample in seen.items():
        lines.append(f"  {kind}: {json.dumps(masked(sample), ensure_ascii=False)[:600]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listen", type=float, default=5.0, help="s receiving before the first heartbeat")
    parser.add_argument("--heartbeat", type=float, default=20.0, help="s of heartbeats")
    parser.add_argument("--after", type=float, default=8.0, help="s receiving after the last heartbeat")
    parser.add_argument("--out", required=True, help="where to write the full capture (JSON); not the repository")
    args = parser.parse_args(argv)
    host = robot_host()
    ipaddress.ip_address(host)  # an address, not a name: replies are matched by source address
    out = os.path.expanduser(args.out)
    if os.path.exists(out):
        parser.error(f"{out} exists; the probe does not overwrite a capture")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    stages = probe(host, args.listen, args.heartbeat, args.after)
    with open(out, "x") as f:
        json.dump(stages, f, indent=2, ensure_ascii=False)
    print(report(stages))
    print(f"full capture: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
