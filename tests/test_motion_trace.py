"""The same trace hook receives only successful normalized motion frames."""
import logging

import pytest

from solarian_agibot_d1 import transport


def test_motion_trace_wire_axes_only(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=transport.__name__)
    monkeypatch.setattr(transport, "TRACE_MOTION", False)
    fake = transport.FakeTransport()
    fake.open()
    fake.send_motion(.1, .2, -.3)
    assert "trace sent" not in caplog.text
    monkeypatch.setattr(transport, "TRACE_MOTION", True)
    fake.send_motion(.1, .2, -.3)
    assert "joystick=[-0.2, -0.1, 0.3, 0.0]" in caplog.text
    fake.read_only = True
    with pytest.raises(transport.ReadOnlyError):
        fake.send_motion(0., 0., 0.)
    assert caplog.text.count("trace sent") == 1
    fake.close()


def test_trace_includes_transport_watchdog_braking(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=transport.__name__)
    monkeypatch.setattr(transport, "TRACE_MOTION", True)
    link = transport.UdpTransport("127.0.0.1", read_only=False)
    sent = []

    def capture(message):
        sent.append(message)
        link._stop.set()

    monkeypatch.setattr(link, "_send", capture)
    link._moving_since_refresh = transport.time.monotonic() - 1.
    link._keepalive()
    assert len(sent) == 2
    assert caplog.text.count("trace sent") == 1
    assert sent[-1]["joystick"] == [0.] * 4
