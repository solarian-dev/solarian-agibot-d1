"""Every test talks to loopback only: a datagram to any other address fails the test."""

import ipaddress
import socket

import pytest

_sendto = socket.socket.sendto


def _loopback_only(self, data, *args):
    address = args[-1]
    host = address[0] if isinstance(address, tuple) else address
    if not ipaddress.ip_address(socket.gethostbyname(host)).is_loopback:
        raise AssertionError(f"a test sent a datagram to {address}; tests talk to loopback only")
    return _sendto(self, data, *args)


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    monkeypatch.setattr(socket.socket, "sendto", _loopback_only)
