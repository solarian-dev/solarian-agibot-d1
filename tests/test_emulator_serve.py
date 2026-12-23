"""`python -m solarian_agibot_d1.emulator`: the emulated dog on loopback, for a rehearsal."""

import json
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from solarian_agibot_d1 import protocol
from solarian_agibot_d1.emulator import DogModel, UdpDog
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.transport import UdpTransport

from helpers import wait_for

# The session's record format (deploy/d1/session/logged.py in the project).
RECORD = re.compile(
    r"^(?P<t>\d\d:\d\d:\d\d\.\d{3}) (?P<level>\S+)\s+\[pid (?P<pid>\d+)\] (?P<logger>[^:]+): (?P<msg>.*)$"
)
UP = re.compile(
    r"^emulator: up on 127\.0\.0\.1:(?P<port>\d+) posture=(?P<posture>\S+) battery=(?P<battery>\S+)"
    r" speed_factor=(?P<factor>\S+) motion_timeout_s=(?P<timeout>\S+)$"
)


class Emulator:
    """The emulator in a process of its own, its stdout read line by line."""

    def __init__(self, *args):
        self.process = subprocess.Popen(
            [sys.executable, "-m", "solarian_agibot_d1.emulator", "--port", "0", *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self.lines: list[str] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        up = self.wait_for_message(UP.match)
        self.port = int(up["port"])

    def _read(self):
        for line in self.process.stdout:
            self.lines.append(line.rstrip("\n"))

    def messages(self):
        return [m["msg"] for line in self.lines if (m := RECORD.match(line))]

    def wait_for_message(self, matches, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for message in self.messages():
                if found := matches(message):
                    return found
            assert self.process.poll() is None, (self.lines, self.process.stderr.read())
            time.sleep(0.02)
        raise AssertionError(f"not logged; got {self.lines}")

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def end(self):
        self.process.send_signal(signal.SIGTERM)
        code = self.process.wait(timeout=5.0)
        self._reader.join(timeout=2.0)
        return code


@pytest.fixture
def emulator(tmp_path):
    emulator = Emulator("--posture", "stand_up", "--battery", "64", "--log", str(tmp_path / "emulator.log"))
    yield emulator
    if emulator.process.poll() is None:
        emulator.process.kill()
        emulator.process.wait()


@pytest.fixture
def client(emulator):
    link = UdpTransport("127.0.0.1", read_only=False, port=emulator.port, bind=("127.0.0.1", 0))
    link.open()
    yield link
    link.close()


def velocity_logged(emulator, forward):
    return emulator.wait_for_message(lambda m: m == f"emulator: velocity {forward:.3f},0.000,0.000")


def walk(client, forward, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        client.send_motion(forward, 0.0, 0.0)
        time.sleep(0.05)


def test_it_binds_loopback_only():
    with UdpDog(DogModel()) as dog:
        assert dog.sock.getsockname()[0] == "127.0.0.1"


def test_a_rehearsal_through_the_emulator_is_logged(emulator, client, tmp_path):
    assert UP.match(emulator.messages()[0]).group("posture", "battery", "factor", "timeout") == (
        "stand_up", "64", "1.0", "0.5"
    )
    wait_for(lambda: client.latest("feedback") is not None and client.latest("dog_state") is not None)
    assert client.latest("feedback")[0]["function"] == "remote"
    assert client.latest("dog_state")[0]["power"] == 64.0

    client.send_cmd(Cmd.SDK_CONTROL)
    emulator.wait_for_message(lambda m: m == "emulator: cmd 0xB3 accepted")
    emulator.wait_for_message(lambda m: m == "emulator: function remote -> sdk")
    wait_for(lambda: client.latest("feedback")[0]["function"] == "sdk")

    walk(client, 0.1, 0.3)
    velocity_logged(emulator, 0.1)
    emulator.send("level 3")
    emulator.wait_for_message(lambda m: m == "emulator: level 3.0")
    walk(client, 0.1, 0.3)
    velocity_logged(emulator, 0.3)
    # The motion controller stops the dog once the stream stops.
    velocity_logged(emulator, 0.0)

    emulator.send("takeover")
    emulator.wait_for_message(lambda m: m == "emulator: takeover (L2+R2+A)")
    emulator.wait_for_message(lambda m: m == "emulator: function sdk -> remote")
    wait_for(lambda: client.latest("feedback")[0]["function"] == "remote")
    # Only the remote drives it now.
    client.send_cmd(Cmd.STAND_UP)
    emulator.wait_for_message(lambda m: m == "emulator: cmd 0x7A ignored")

    assert emulator.end() == 0
    stopping = re.fullmatch(r"emulator: stopping heartbeats=(\d+) violations=0", emulator.messages()[-1])
    assert stopping and int(stopping[1]) > 5
    logged = [RECORD.match(line) for line in (tmp_path / "emulator.log").read_text().splitlines()]
    assert all(logged) and {m["logger"] for m in logged} == {"solarian_agibot_d1.emulator"}
    assert [m["msg"] for m in logged] == emulator.messages()
    assert all(m["msg"].startswith("emulator: ") for m in logged)


def test_what_the_client_may_never_send_is_a_violation(emulator):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        forbidden = {"type": "cmd", "role": protocol.ROLE, "cmd": 0x5A}
        sock.sendto(json.dumps(forbidden).encode(), ("127.0.0.1", emulator.port))
        found = emulator.wait_for_message(lambda m: m.startswith("emulator: violation ") and m)
    assert "allow-list" in found
    record = next(RECORD.match(line) for line in emulator.lines if "violation" in line)
    assert record["level"] == "WARN"
    emulator.send("quit")
    assert emulator.process.wait(timeout=5.0) == 0
    emulator._reader.join(timeout=2.0)
    assert emulator.messages()[-1] == "emulator: stopping heartbeats=0 violations=1"


def test_a_level_out_of_range_or_an_unknown_command_changes_nothing(emulator):
    emulator.send("level 9")
    emulator.wait_for_message(lambda m: m.startswith("emulator: the level is a factor"))
    emulator.send("jump")
    emulator.wait_for_message(lambda m: m.startswith("emulator: unknown command 'jump'"))
    assert not [m for m in emulator.messages() if m.startswith("emulator: level ")]
    assert emulator.end() == 0


def test_a_port_in_use_is_an_error():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:
        taken.bind(("127.0.0.1", 0))
        result = subprocess.run(
            [sys.executable, "-m", "solarian_agibot_d1.emulator", "--port", str(taken.getsockname()[1])],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10.0,
        )
    assert result.returncode == 1
    assert "emulator: cannot bind 127.0.0.1:" in result.stdout


def test_the_options_are_checked():
    result = subprocess.run(
        [sys.executable, "-m", "solarian_agibot_d1.emulator", "--battery", "120"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10.0,
    )
    assert result.returncode == 2 and "--battery" in result.stderr
