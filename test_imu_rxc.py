"""Unit tests for imu_rxc.py — synthetic RXC patch round-trips."""

from __future__ import annotations

import unittest

from imu_rxc import (
    ImuMapping,
    build_minimal_rxc,
    checksum_ok,
    decode_imu_channels,
    decode_imu_mapping,
    inspect_rxc,
    mapping_preview_matrix,
    mappings_match,
    patch_imu_mapping,
    validate_orientation,
    walk_rxc,
)
from live_imu import ChannelStats, resolve_attitude, resolve_axes


class ImuRxcTests(unittest.TestCase):
    def test_build_and_decode_default(self):
        data = build_minimal_rxc()
        mapping = decode_imu_mapping(data)
        self.assertIsNotNone(mapping)
        self.assertEqual(mapping.x_plus_face, "DEFAULT")
        self.assertEqual(mapping.z_plus_face, "DEFAULT")
        self.assertEqual(mapping.frame, "FLU")
        info = inspect_rxc(data)
        self.assertTrue(info["checksums_ok"])
        self.assertEqual(info["block_count"], 2)

    def test_decode_imu_channels_from_rxc(self):
        # UIDs deliberately non-contiguous / non-8/9/10 so inference would
        # not accidentally match — config is the source of truth.
        data = build_minimal_rxc(
            accel=(17, 18, 19),
            gyro=(20, 21, 22),
            attitude=(101, 102, 103),
            impact=99,
        )
        channels = decode_imu_channels(data)
        self.assertEqual(channels.accel, (17, 18, 19))
        self.assertEqual(channels.gyro, (20, 21, 22))
        self.assertEqual(channels.impact, 99)
        self.assertEqual(channels.pitch, 101)
        self.assertEqual(channels.roll, 102)
        self.assertEqual(channels.yaw, 103)
        self.assertEqual(channels.names[17], "Accel X")
        self.assertEqual(channels.names[101], "Orient PITCH")
        self.assertEqual(channels.names[99], "Accel IMPACT")
        info = inspect_rxc(data)
        self.assertTrue(info["checksums_ok"])
        self.assertEqual(info["channels"].accel, (17, 18, 19))

    def test_resolve_axes_prefers_rxc_over_wrong_inference(self):
        # Flat device: true accel 8/9/10 has Z≈1. A false contiguous triple
        # 9/10/11 also has |a|≈1 and used to win via the IMPACT heuristic.
        stats = {}
        for uid, value in ((8, 0.01), (9, -0.02), (10, 1.00),
                           (11, 0.0), (12, 1.00)):
            s = ChannelStats(uid)
            for _ in range(5):
                s.push(value)
            stats[uid] = s
        rxc = decode_imu_channels(build_minimal_rxc(
            accel=(8, 9, 10), attitude=(15, 16, 17)))
        mapping = resolve_axes(stats, rxc)
        self.assertEqual(mapping["accel"], (8, 9, 10))
        self.assertIn("RXC", mapping["source"])

        # Without RXC the old heuristic can still pick a wrong triple — that
        # path remains as fallback only.
        inferred = resolve_axes(stats, None)
        self.assertIsNotNone(inferred)

    def test_resolve_attitude_from_rxc(self):
        stats = {}
        for uid, value in ((8, 0.0), (9, 0.0), (10, 1.0),
                           (40, -0.1), (41, 0.2), (42, 0.0)):
            s = ChannelStats(uid)
            for _ in range(5):
                s.push(value)
            stats[uid] = s
        rxc = decode_imu_channels(build_minimal_rxc(
            accel=(8, 9, 10), attitude=(40, 41, 42)))
        found = resolve_attitude(stats, (8, 9, 10), rxc)
        self.assertEqual(found["pitch"], 40)
        self.assertEqual(found["roll"], 41)
        self.assertEqual(found["yaw"], 42)
        self.assertIn("RXC", found["source"])

    def test_patch_faces_frame_only_changes_allowed_bytes(self):
        base = build_minimal_rxc()
        target = ImuMapping(
            uid=18,
            x_plus_face="FRONT",
            z_plus_face="TOP",
            frame="FLU",
        )
        patched, parsed = patch_imu_mapping(base, target)
        self.assertTrue(parsed["checksums_ok"])
        decoded = parsed["imu"]
        self.assertEqual(decoded.x_plus_face, "FRONT")
        self.assertEqual(decoded.z_plus_face, "TOP")
        self.assertEqual(decoded.frame, "FLU")
        self.assertEqual(len(patched), len(base))

        blocks = walk_rxc(base)
        cfg, imu = blocks[0], blocks[1]
        allowed = set(range(cfg.offset, cfg.offset + cfg.length)) | set(
            range(imu.offset, imu.offset + imu.length))
        stray = [i for i, (a, b) in enumerate(zip(base, patched))
                 if a != b and i not in allowed]
        self.assertEqual(stray, [])
        self.assertTrue(checksum_ok(patched, imu))
        self.assertTrue(checksum_ok(patched, cfg))

    def test_patch_offsets_and_bias_round_trip(self):
        base = build_minimal_rxc()
        target = ImuMapping(
            uid=18,
            x_plus_face="RIGHT",
            z_plus_face="TOP",
            frame="FRD",
            use_manual_offset=True,
            roll_offset=1.5,
            pitch_offset=-2.25,
            yaw_offset=90.0,
            use_manual_gyro_bias=True,
            gyro_x_bias=-0.781,
            gyro_y_bias=-0.196,
            gyro_z_bias=0.001,
        )
        patched, parsed = patch_imu_mapping(base, target)
        decoded = parsed["imu"]
        self.assertEqual(decoded.x_plus_face, "RIGHT")
        self.assertEqual(decoded.z_plus_face, "TOP")
        self.assertEqual(decoded.frame, "FRD")
        self.assertTrue(decoded.use_manual_offset)
        self.assertAlmostEqual(decoded.roll_offset, 1.5, places=5)
        self.assertAlmostEqual(decoded.pitch_offset, -2.25, places=5)
        self.assertAlmostEqual(decoded.yaw_offset, 90.0, places=5)
        self.assertTrue(decoded.use_manual_gyro_bias)
        self.assertAlmostEqual(decoded.gyro_x_bias, -0.781, places=5)
        self.assertAlmostEqual(decoded.gyro_y_bias, -0.196, places=5)
        self.assertAlmostEqual(decoded.gyro_z_bias, 0.001, places=5)

    def test_validate_perpendicular_faces(self):
        validate_orientation("FRONT", "TOP", "FLU")
        with self.assertRaises(ValueError):
            validate_orientation("FRONT", "BACK", "FLU")
        with self.assertRaises(ValueError):
            validate_orientation("DEFAULT", "TOP", "FLU")

    def test_preview_matrix_identity_for_default(self):
        mapping = ImuMapping(
            uid=1, x_plus_face="DEFAULT", z_plus_face="DEFAULT", frame="FLU")
        m = mapping_preview_matrix(mapping)
        self.assertEqual(m[0], (1.0, 0.0, 0.0))
        self.assertEqual(m[1], (0.0, 1.0, 0.0))
        self.assertEqual(m[2], (0.0, 0.0, 1.0))

    def test_missing_imu_returns_none(self):
        # Config-only synthetic: truncate after config block.
        full = build_minimal_rxc()
        blocks = walk_rxc(full)
        cfg_only = full[:blocks[0].length]
        # walk_rxc requires trailing check — build a lone config that walks.
        self.assertIsNone(decode_imu_mapping(cfg_only))


    def test_mappings_match(self):
        a = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                       frame="FLU", use_manual_offset=True, roll_offset=1.0)
        b = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                       frame="FLU", use_manual_offset=True, roll_offset=1.0)
        c = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="BOTTOM",
                       frame="FLU")
        self.assertEqual(mappings_match(a, b), [])
        mism = mappings_match(a, c)
        self.assertTrue(any("IMUZPlusFace" in m for m in mism))


if __name__ == "__main__":
    unittest.main()
