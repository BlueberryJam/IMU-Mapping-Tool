"""Unit tests for live_imu.decode_buffer — dense / truncated high-rate payloads."""

from __future__ import annotations

import queue
import struct
import unittest

import viewer
from live_imu import BUF_SIZE, DecodeResult, decode_buffer


def _record(uid: int, value: float, ticks: int = 100000, dlc: int = 4) -> bytes:
    """One live USB record: uid, pad, dlc, timestamp, float32 payload."""
    body = bytearray(8 + dlc)
    body[0] = uid & 0xFF
    body[1] = (uid >> 8) & 0xFF
    body[3] = dlc
    body[4:8] = ticks.to_bytes(4, "little")
    struct.pack_into("<f", body, 8, value)
    if dlc > 4:
        body[12:] = b"\x00" * (dlc - 4)
    return bytes(body)


def _buffer(*records: bytes, byte_count: int | None = None,
            size: int | None = None) -> bytes:
    """Build a host buffer with LE payload byte-count header."""
    payload = b"".join(records)
    count = len(payload) if byte_count is None else byte_count
    raw = bytearray(2) + bytearray(payload)
    raw[0] = count & 0xFF
    raw[1] = (count >> 8) & 0xFF
    if size is not None:
        if len(raw) < size:
            raw.extend(b"\x00" * (size - len(raw)))
        else:
            raw = raw[:size]
    return bytes(raw)


class DecodeBufferTests(unittest.TestCase):
    def test_empty_header(self):
        result = decode_buffer(b"\x00\x00" + b"\x00" * 20)
        self.assertIsInstance(result, DecodeResult)
        self.assertEqual(result.samples, [])
        self.assertFalse(result.truncated)
        self.assertEqual(result.byte_count, 0)

    def test_single_float_channel(self):
        result = decode_buffer(_buffer(_record(14, 0.97)))
        self.assertFalse(result.truncated)
        self.assertEqual(result.byte_count, 12)
        self.assertEqual(len(result.samples), 1)
        self.assertEqual(result.samples[0].uid, 14)
        self.assertAlmostEqual(result.samples[0].value, 0.97, places=5)
        self.assertAlmostEqual(result.samples[0].timestamp, 1.0, places=5)

    def test_dense_18_channels_fit_in_4096(self):
        # 18 float channels × 12 bytes = 216 — classic dense IMU burst.
        records = [_record(100 + i, float(i) * 0.1) for i in range(18)]
        raw = _buffer(*records, size=BUF_SIZE)
        result = decode_buffer(raw)
        self.assertFalse(result.truncated)
        self.assertEqual(result.byte_count, 18 * 12)
        self.assertEqual(len(result.samples), 18)
        self.assertEqual(result.samples[0].uid, 100)
        self.assertEqual(result.samples[-1].uid, 117)
        self.assertAlmostEqual(result.samples[-1].value, 1.7, places=5)

    def test_high_rate_multi_sample_burst(self):
        # Several timestamps of a 10-channel set — still well inside 4096.
        records = []
        for tick in (100000, 200000, 300000, 400000):
            for uid in range(10, 20):
                records.append(_record(uid, float(uid), ticks=tick))
        raw = _buffer(*records, size=BUF_SIZE)
        result = decode_buffer(raw)
        self.assertFalse(result.truncated)
        self.assertEqual(len(result.samples), 40)
        self.assertEqual(result.byte_count, 40 * 12)
        self.assertLess(2 + result.byte_count, BUF_SIZE)

    def test_truncated_byte_count_returns_partial(self):
        # Three full records (36 bytes) but header claims 100, and the host
        # buffer is only large enough for two complete 12-byte records.
        records = [_record(8, 1.0), _record(9, 2.0), _record(10, 3.0)]
        payload = b"".join(records)
        # Keep header + two full records only (2 + 24 = 26 bytes).
        raw = bytearray(2) + bytearray(payload[:24])
        raw[0] = 100  # claim 100 payload bytes
        raw[1] = 0
        result = decode_buffer(bytes(raw))
        self.assertTrue(result.truncated)
        self.assertEqual(result.byte_count, 100)
        self.assertEqual(len(result.samples), 2)
        self.assertEqual([s.uid for s in result.samples], [8, 9])

    def test_truncated_does_not_throw(self):
        # Header past end of a tiny buffer — must not raise.
        raw = b"\xff\xff" + b"\x01\x00\x00\x04\x00\x00\x00\x00"
        result = decode_buffer(raw)
        self.assertTrue(result.truncated)
        self.assertIsInstance(result.samples, list)

    def test_buf_size_is_enlarged(self):
        self.assertGreaterEqual(BUF_SIZE, 4096)


class PollerStopNeverRaises(unittest.TestCase):
    """Send stops the poller to free the USB handle before pushing a config.

    Python 3.14 raises RuntimeError off a dead thread handle. When that
    escaped stop(), the send died before scheduling the push: stream already
    stopped, panel left disabled, nothing in the log but a console traceback.
    Bench symptom was "clicked Send and it froze the USB connection".
    """

    def _poller(self, failing: str):
        p = viewer.Poller(dll=None, out=queue.Queue())

        def boom(*_args, **_kwargs):
            raise RuntimeError("Failed joining thread")

        setattr(p, failing, boom)
        if failing == "join":
            p.is_alive = lambda: True     # force stop() as far as the join
        return p

    def test_dead_handle_on_is_alive(self):
        poller = self._poller("is_alive")
        poller.stop(join_timeout=0.01)             # must not raise
        self.assertTrue(poller._stop.is_set())

    def test_dead_handle_on_join(self):
        poller = self._poller("join")
        poller.stop(join_timeout=0.01)             # must not raise
        self.assertTrue(poller._stop.is_set())


if __name__ == "__main__":
    unittest.main()
