"""Unit tests for imu_rxc.py — synthetic RXC patch round-trips."""

from __future__ import annotations

import unittest

import math
from dataclasses import replace

from imu_rxc import (
    BLOCK_IMU,
    CONVENTION_ADDS,
    CONVENTION_SUBTRACTS,
    CONVENTION_UNKNOWN,
    DEFAULT_X_FACE,
    DEFAULT_Y_FACE,
    DEFAULT_Z_FACE,
    IMU_MIN_LENGTH,
    ImuMapping,
    build_auto_mapping,
    build_minimal_rxc,
    calibration_deltas,
    checksum_ok,
    cross,
    decode_imu_channels,
    decode_imu_mapping,
    detect_mount_up,
    effective_gyro_bias,
    effective_offsets,
    ensure_imu_mapping_block,
    infer_apply_convention,
    inspect_rxc,
    level_offset,
    mapping_from_fields,
    mapping_preview_matrix,
    mapping_to_fields,
    mappings_match,
    reconcile_field,
    nearest_face,
    orientation_basis,
    patch_imu_mapping,
    perpendicular_faces,
    remapped_accel_to_case,
    resolved_faces,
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
        # Rexdesk allows mixed DEFAULT + face; treat as identity, not an error.
        validate_orientation("DEFAULT", "TOP", "FLU")
        validate_orientation("DEFAULT", "RIGHT", "FLU")

    def test_preview_matrix_identity_for_default(self):
        mapping = ImuMapping(
            uid=1, x_plus_face="DEFAULT", z_plus_face="DEFAULT", frame="FLU")
        m = mapping_preview_matrix(mapping)
        self.assertEqual(m[0], (1.0, 0.0, 0.0))
        self.assertEqual(m[1], (0.0, 1.0, 0.0))
        self.assertEqual(m[2], (0.0, 0.0, 1.0))
        # Mixed DEFAULT/RIGHT (seen on devices via Rexdesk) is also identity
        # until the UI auto-fills the remaining DEFAULT to a concrete face.
        mixed = ImuMapping(
            uid=1, x_plus_face="DEFAULT", z_plus_face="RIGHT", frame="FLU")
        m2 = mapping_preview_matrix(mixed)
        self.assertEqual(m2, m)

    def test_resolved_faces_default_is_chip(self):
        mapping = ImuMapping(
            uid=1, x_plus_face="DEFAULT", z_plus_face="DEFAULT", frame="FLU")
        self.assertEqual(
            resolved_faces(mapping),
            (DEFAULT_X_FACE, DEFAULT_Y_FACE, DEFAULT_Z_FACE),
        )
        self.assertEqual(
            resolved_faces(mapping),
            ("FRONT", "LEFT", "TOP"),
        )

    def test_resolved_faces_front_right_matches_basis(self):
        mapping = ImuMapping(
            uid=1, x_plus_face="FRONT", z_plus_face="RIGHT", frame="FLU")
        x, y, z = resolved_faces(mapping)
        self.assertEqual(x, "FRONT")
        self.assertEqual(z, "RIGHT")
        cols = orientation_basis("FRONT", "RIGHT", "FLU")
        y_from_basis, _ = nearest_face(cols[1])
        self.assertEqual(y, y_from_basis)
        # cross(RIGHT, FRONT) = +Z → TOP under FLU
        self.assertEqual(y, nearest_face(cross((0.0, -1.0, 0.0),
                                               (1.0, 0.0, 0.0)))[0])

    def test_missing_imu_returns_none(self):
        # Config-only synthetic: truncate after config block.
        full = build_minimal_rxc()
        blocks = walk_rxc(full)
        cfg_only = full[:blocks[0].length]
        # walk_rxc requires trailing check — build a lone config that walks.
        self.assertIsNone(decode_imu_mapping(cfg_only))

    def test_ensure_injects_imu_block(self):
        full = build_minimal_rxc()
        blocks = walk_rxc(full)
        cfg_only = full[:blocks[0].length]
        self.assertIsNone(decode_imu_mapping(cfg_only))

        extended, mapping, injected = ensure_imu_mapping_block(cfg_only)
        self.assertTrue(injected)
        self.assertEqual(mapping.x_plus_face, "DEFAULT")
        self.assertEqual(mapping.z_plus_face, "DEFAULT")
        self.assertEqual(mapping.frame, "FLU")
        self.assertEqual(len(extended), len(cfg_only) + IMU_MIN_LENGTH)
        self.assertIsNotNone(decode_imu_mapping(extended))

        # Second call is a no-op.
        again, mapping2, injected2 = ensure_imu_mapping_block(extended)
        self.assertFalse(injected2)
        self.assertEqual(again, extended)
        self.assertEqual(mapping2.uid, mapping.uid)

    def test_patch_injects_then_writes_faces(self):
        full = build_minimal_rxc()
        cfg_only = full[:walk_rxc(full)[0].length]
        target = ImuMapping(
            uid=1, x_plus_face="FRONT", z_plus_face="TOP", frame="FRD")
        patched, parsed = patch_imu_mapping(cfg_only, target)
        self.assertGreater(len(patched), len(cfg_only))
        decoded = parsed["imu"]
        self.assertEqual(decoded.x_plus_face, "FRONT")
        self.assertEqual(decoded.z_plus_face, "TOP")
        self.assertEqual(decoded.frame, "FRD")
        # Round-trip decode from bytes.
        self.assertEqual(decode_imu_mapping(patched).summary(),
                         "FRONT/TOP/FRD")

    def test_ensure_avoids_uid_collision(self):
        # Config uid is 1 in build_minimal — inject must not reuse it.
        full = build_minimal_rxc()
        cfg_only = full[:walk_rxc(full)[0].length]
        clash = ImuMapping(
            uid=1, x_plus_face="LEFT", z_plus_face="TOP", frame="FLU")
        _data, mapping, injected = ensure_imu_mapping_block(cfg_only, clash)
        self.assertTrue(injected)
        self.assertNotEqual(mapping.uid, 1)
        self.assertEqual(mapping.x_plus_face, "LEFT")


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


class AutoMountTests(unittest.TestCase):
    def test_nearest_face_snaps_to_axis(self):
        self.assertEqual(nearest_face((0.0, 0.0, 1.0))[0], "TOP")
        self.assertEqual(nearest_face((0.0, 0.0, -1.0))[0], "BOTTOM")
        self.assertEqual(nearest_face((1.0, 0.0, 0.0))[0], "FRONT")
        self.assertEqual(nearest_face((-1.0, 0.0, 0.0))[0], "BACK")
        self.assertEqual(nearest_face((0.0, 1.0, 0.0))[0], "LEFT")
        self.assertEqual(nearest_face((0.0, -1.0, 0.0))[0], "RIGHT")
        # Slightly tilted still snaps to the dominant axis, cos < 1.
        face, cos = nearest_face((0.05, -0.02, 0.998))
        self.assertEqual(face, "TOP")
        self.assertLess(cos, 1.0)

    def test_perpendicular_faces_excludes_axis(self):
        perp = perpendicular_faces("TOP")
        self.assertEqual(set(perp), {"FRONT", "BACK", "LEFT", "RIGHT"})
        self.assertNotIn("TOP", perp)
        self.assertNotIn("BOTTOM", perp)

    def test_detect_mount_up_flat_device(self):
        det = detect_mount_up((0.0, 0.0, 1.0))
        self.assertEqual(det.up_face, "TOP")
        self.assertAlmostEqual(det.up_cos, 1.0, places=6)
        self.assertEqual(set(det.forward_candidates),
                         {"FRONT", "BACK", "LEFT", "RIGHT"})
        self.assertLess(det.tilt_deg, 0.01)

    def test_detect_mount_up_on_its_side(self):
        # Device standing on its FRONT face: gravity along +X.
        det = detect_mount_up((0.99, 0.01, 0.02))
        self.assertEqual(det.up_face, "FRONT")
        self.assertIn("TOP", det.forward_candidates)
        self.assertIn("LEFT", det.forward_candidates)

    def _corrected_gravity(self, mapping, accel):
        """Gravity expressed in the offset-corrected output frame."""
        mc = mapping_preview_matrix(mapping)          # cols = output in case
        n = math.sqrt(sum(c * c for c in accel))
        a = tuple(c / n for c in accel)               # unit, like the sensor
        return (
            mc[0][0] * a[0] + mc[1][0] * a[1] + mc[2][0] * a[2],
            mc[0][1] * a[0] + mc[1][1] * a[1] + mc[2][1] * a[2],
            mc[0][2] * a[0] + mc[1][2] * a[1] + mc[2][2] * a[2],
        )

    def test_level_offset_cancels_tilt_flu(self):
        # TOP up, FRONT forward, but mounted tilted a few degrees each way.
        accel = (0.06, -0.10, 0.9927)                 # ~ small pitch/roll
        roll, pitch, yaw = level_offset("FRONT", "TOP", "FLU", accel)
        self.assertEqual(yaw, 0.0)
        mapping = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                             frame="FLU", use_manual_offset=True,
                             roll_offset=roll, pitch_offset=pitch,
                             yaw_offset=yaw)
        gx, gy, gz = self._corrected_gravity(mapping, accel)
        self.assertAlmostEqual(gx, 0.0, places=4)
        self.assertAlmostEqual(gy, 0.0, places=4)
        self.assertAlmostEqual(gz, 1.0, places=4)     # +Z up for FLU

    def test_live_stream_carries_the_face_remap(self):
        """A flat logger streams 1 g on -Y when configured BACK/RIGHT.

        Measured on REX03_A1_B014_SN0004248 (fw 3.89.10 RC) lying flat on the
        bench with BACK/RIGHT/FLU on the device. A board-mounted chip cannot
        read -1 g on Y with the board horizontal, so the remap is applied to
        the accel channels, not only to Orient. Live symptom: the mesh was
        drawn standing on its side while the device sat flat.
        """
        streamed = (-0.0090, -1.0150, -0.0217)
        on_device = ImuMapping(uid=67, x_plus_face="BACK",
                               z_plus_face="RIGHT", frame="FLU")
        self.assertEqual(detect_mount_up(streamed).up_face, "RIGHT")

        case = remapped_accel_to_case(on_device, streamed)
        self.assertAlmostEqual(case[2], 1.015, places=3)   # flat: gravity on +Z
        self.assertLess(abs(case[0]), 0.05)
        self.assertLess(abs(case[1]), 0.05)
        self.assertEqual(detect_mount_up(case).up_face, "TOP")

    def test_default_face_disables_the_remap(self):
        """Why the original bench check was invalid.

        It changed Z Plus Face only, leaving X Plus Face at DEFAULT. Mixed
        DEFAULT means no remap at all, so the stream could not move and the
        tool concluded the remap never reaches the accel channels.
        """
        flat = (0.0, 0.0, 1.0)
        mixed = ImuMapping(uid=1, x_plus_face="DEFAULT", z_plus_face="RIGHT",
                           frame="FLU")
        self.assertEqual(remapped_accel_to_case(mixed, flat), flat)

    def test_level_offset_from_mesh_frame_swaps_roll_pitch_on_air(self):
        """AIR: the enclosure is Rz(-90°) from the chip; offsets use the chip.

        Computing the offset from the enclosure/case vector puts the correction
        in roll; the logger needs it in pitch. Live symptom: Orient ROLL/PITCH
        both stay ~±tilt after Apply. Offset from raw flattens Orient.
        """
        tilt = math.radians(6.5)
        raw = (-math.sin(tilt), 0.0, math.cos(tilt))   # Accel X ≈ -0.11
        # viewer.CHIP_MOUNT["air"] = (0, 0, -90)
        rz = math.radians(-90.0)
        c, s = math.cos(rz), math.sin(rz)
        case = (c * raw[0] - s * raw[1], s * raw[0] + c * raw[1], raw[2])

        roll_case, pitch_case, _ = level_offset("FRONT", "TOP", "FLU", case)
        roll_raw, pitch_raw, _ = level_offset("FRONT", "TOP", "FLU", raw)
        # Case-frame math parks the correction in roll; sensor-frame in pitch.
        self.assertAlmostEqual(abs(roll_case), 6.5, places=1)
        self.assertAlmostEqual(pitch_case, 0.0, places=4)
        self.assertAlmostEqual(roll_raw, 0.0, places=4)
        self.assertAlmostEqual(abs(pitch_raw), 6.5, places=1)

        # Wrong (old) offsets applied in the sensor frame leave ~±tilt on both.
        wrong = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                           frame="FLU", use_manual_offset=True,
                           roll_offset=roll_case, pitch_offset=pitch_case)
        wx, wy, wz = self._corrected_gravity(wrong, raw)
        self.assertGreater(abs(wx), 0.05)
        self.assertGreater(abs(wy), 0.05)

        # Correct: build_auto_mapping fed the raw stream flattens Orient.
        right = build_auto_mapping(
            1, "FRONT", "TOP", "FLU",
            accel_sensor=raw, use_manual_offset=True)
        gx, gy, gz = self._corrected_gravity(right, raw)
        self.assertAlmostEqual(gx, 0.0, places=4)
        self.assertAlmostEqual(gy, 0.0, places=4)
        self.assertAlmostEqual(gz, 1.0, places=4)

    def test_remapped_accel_to_case_ignores_manual_offsets(self):
        """The accel stream is NOT offset-corrected, so undoing it must not be.

        Measured on REX03_A1_B014_SN0004248 (fw 3.89.10 RC), parked on the
        bench, FRONT/TOP/FLU: with pitch offset +20 the accel channels read
        (+0.0049,+0.0191,+1.0157), and with offsets off (+0.0044,+0.0192,
        +1.0159) — the same to 0.03 deg. A 20 deg rotation would have shown
        ~0.34 g on X. Manual Offset lands on the Orient angles alone.

        The old behaviour re-applied the offsets here, which rotated the mesh
        and the mount detection by the calibration on any calibrated unit.
        """
        tilt = math.radians(5.0)
        stream = (math.sin(tilt), 0.0, math.cos(tilt))
        mapping = build_auto_mapping(
            18, "FRONT", "TOP", "FLU",
            accel_sensor=stream, use_manual_offset=True)
        self.assertNotAlmostEqual(mapping.pitch_offset, 0.0, places=3)

        # FRONT/TOP/FLU is an identity face remap, so with the offsets rightly
        # ignored the stream passes through untouched.
        recovered = remapped_accel_to_case(mapping, stream)
        for got, want in zip(recovered, stream):
            self.assertAlmostEqual(got, want, places=6)

        # Auto-detect therefore still sees the real 5 deg residual on a
        # calibrated unit, and recomputes the same offsets rather than zeroing.
        det = detect_mount_up(recovered)
        self.assertEqual(det.up_face, "TOP")
        self.assertAlmostEqual(det.tilt_deg, 5.0, places=1)
        again = build_auto_mapping(18, "FRONT", "TOP", "FLU",
                                   accel_sensor=recovered,
                                   use_manual_offset=True)
        self.assertAlmostEqual(again.pitch_offset, mapping.pitch_offset,
                               places=5)

    def test_remapped_accel_to_case_still_undoes_the_face_remap(self):
        """Offsets are ignored, the face remap is not — both at once."""
        flat_stream = (-0.0090, -1.0150, -0.0217)      # BACK/RIGHT, lying flat
        mapping = ImuMapping(uid=67, x_plus_face="BACK", z_plus_face="RIGHT",
                             frame="FLU", use_manual_offset=True,
                             roll_offset=3.0, pitch_offset=-2.0)
        case = remapped_accel_to_case(mapping, flat_stream)
        self.assertAlmostEqual(case[2], 1.015, places=3)
        self.assertEqual(detect_mount_up(case).up_face, "TOP")

    def test_level_offset_cancels_tilt_frd(self):
        # FRD: same physical mount, level output gravity is -Z.
        accel = (0.06, -0.10, 0.9927)
        roll, pitch, yaw = level_offset("FRONT", "TOP", "FRD", accel)
        mapping = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                             frame="FRD", use_manual_offset=True,
                             roll_offset=roll, pitch_offset=pitch,
                             yaw_offset=yaw)
        gx, gy, gz = self._corrected_gravity(mapping, accel)
        self.assertAlmostEqual(gx, 0.0, places=4)
        self.assertAlmostEqual(gy, 0.0, places=4)
        self.assertAlmostEqual(gz, -1.0, places=4)    # -Z up for FRD

    def test_level_offset_zero_when_already_level(self):
        roll, pitch, yaw = level_offset("FRONT", "TOP", "FLU", (0.0, 0.0, 1.0))
        self.assertAlmostEqual(roll, 0.0, places=6)
        self.assertAlmostEqual(pitch, 0.0, places=6)
        self.assertEqual(yaw, 0.0)

    def test_build_auto_mapping_respects_flags(self):
        accel = (0.06, -0.10, 0.9927)
        gyro = (-0.7, 0.2, 0.01)
        # Boxes unticked: offset/bias stay off and zero even though data given.
        off = build_auto_mapping(18, "FRONT", "TOP", "FLU", accel_sensor=accel,
                                 use_manual_offset=False,
                                 use_manual_gyro_bias=False, gyro_bias=gyro)
        self.assertFalse(off.use_manual_offset)
        self.assertEqual(off.roll_offset, 0.0)
        self.assertEqual(off.pitch_offset, 0.0)
        self.assertFalse(off.use_manual_gyro_bias)
        self.assertEqual(off.gyro_x_bias, 0.0)

        # Boxes ticked: values auto-filled.
        on = build_auto_mapping(18, "FRONT", "TOP", "FLU", accel_sensor=accel,
                                use_manual_offset=True,
                                use_manual_gyro_bias=True, gyro_bias=gyro)
        self.assertTrue(on.use_manual_offset)
        self.assertNotAlmostEqual(on.pitch_offset, 0.0, places=3)
        self.assertTrue(on.use_manual_gyro_bias)
        self.assertAlmostEqual(on.gyro_x_bias, -0.7, places=6)
        self.assertAlmostEqual(on.gyro_y_bias, 0.2, places=6)

    def test_build_auto_mapping_patches_and_verifies(self):
        # End-to-end: an auto mapping survives the real patch/round-trip.
        base = build_minimal_rxc()
        accel = (0.02, 0.03, 0.999)
        mapping = build_auto_mapping(18, "LEFT", "TOP", "FLU",
                                     accel_sensor=accel, use_manual_offset=True)
        patched, parsed = patch_imu_mapping(base, mapping)
        self.assertTrue(parsed["checksums_ok"])
        decoded = parsed["imu"]
        self.assertEqual(decoded.x_plus_face, "LEFT")
        self.assertEqual(decoded.z_plus_face, "TOP")
        self.assertTrue(decoded.use_manual_offset)


class FieldRoundTripTests(unittest.TestCase):
    """pull -> panel -> send must not change a value nobody edited.

    This is the path a sign transform would hide in: the send-time verify
    compares the device against the same rebuilt mapping, so anything applied
    on the way out is confirmed rather than caught. These tests pin the value
    that actually reaches the device across repeated cycles, which is the one
    thing a self-consistent mistake cannot satisfy.
    """

    # A realistic calibration, plus precision the panel cannot display.
    CALIBRATED = ImuMapping(
        uid=1, x_plus_face="FRONT", z_plus_face="TOP", frame="FLU",
        use_manual_offset=True,
        roll_offset=0.9223456, pitch_offset=5.9290123, yaw_offset=0.0,
        use_manual_gyro_bias=True,
        gyro_x_bias=0.19, gyro_y_bias=0.15, gyro_z_bias=-0.413)

    def _cycle(self, mapping: ImuMapping) -> ImuMapping:
        """One pull -> panel -> rebuild hop, as the viewer does it."""
        fields = mapping_to_fields(mapping)
        return mapping_from_fields(fields, uid=mapping.uid, held=mapping)

    def test_untouched_fields_survive_a_cycle_exactly(self):
        self.assertEqual(self._cycle(self.CALIBRATED), self.CALIBRATED)

    def test_display_precision_is_not_written_back(self):
        # Without `held` the panel's 3 decimals are all that is left — which is
        # why the viewer always passes it.
        rounded = mapping_from_fields(mapping_to_fields(self.CALIBRATED),
                                      uid=1)
        self.assertAlmostEqual(rounded.pitch_offset, 5.929, places=6)
        self.assertNotAlmostEqual(rounded.pitch_offset, 5.9290123, places=6)

    def test_a_real_edit_still_wins(self):
        fields = mapping_to_fields(self.CALIBRATED)
        fields["pitch_offset"] = "-5.929"
        edited = mapping_from_fields(fields, uid=1, held=self.CALIBRATED)
        self.assertAlmostEqual(edited.pitch_offset, -5.929, places=6)
        # Neighbouring fields keep full precision.
        self.assertEqual(edited.roll_offset, self.CALIBRATED.roll_offset)

    def test_reconcile_field_keeps_held_only_for_its_display_form(self):
        self.assertEqual(reconcile_field("5.929", 5.9290123), 5.9290123)
        self.assertEqual(reconcile_field("5.930", 5.9290123), 5.930)
        self.assertEqual(reconcile_field("  -0.413 ", None), -0.413)
        self.assertEqual(reconcile_field("junk", 5.9290123), 5.9290123)
        self.assertEqual(reconcile_field("junk", None), 0.0)

    def test_unparseable_text_keeps_the_held_value(self):
        fields = mapping_to_fields(self.CALIBRATED)
        fields["pitch_offset"] = ""
        kept = mapping_from_fields(fields, uid=1, held=self.CALIBRATED)
        self.assertEqual(kept.pitch_offset, self.CALIBRATED.pitch_offset)

    def test_flags_and_faces_round_trip(self):
        off = replace(self.CALIBRATED, use_manual_offset=False,
                      use_manual_gyro_bias=False, x_plus_face="BACK",
                      z_plus_face="RIGHT", frame="FRD")
        self.assertEqual(self._cycle(off), off)

    @staticmethod
    def _imu_block_bytes(data: bytes) -> bytes:
        block = next(b for b in walk_rxc(data) if b.block_type == BLOCK_IMU)
        return bytes(data[block.offset:block.offset + block.length])

    def test_double_send_writes_an_identical_imu_block(self):
        """Sending the same mapping twice must be a no-op on the IMU block.

        A negation applied in the writer instead of at capture shows up here
        immediately: the second write would land a different value.

        Only the IMU block is compared. The Configuration GUID deliberately
        fingerprints the base file it was patched from (patch_imu_mapping), so
        re-patching an already-patched config always moves it.
        """
        base = build_minimal_rxc()
        first, parsed = patch_imu_mapping(base, self.CALIBRATED)
        again, _ = patch_imu_mapping(first, self._cycle(parsed["imu"]))
        self.assertEqual(self._imu_block_bytes(first),
                         self._imu_block_bytes(again))

    def test_five_cycles_do_not_drift_or_oscillate(self):
        data = build_minimal_rxc()
        data, parsed = patch_imu_mapping(data, self.CALIBRATED)
        mapping = parsed["imu"]
        seen = []
        for _ in range(5):
            data, parsed = patch_imu_mapping(data, self._cycle(mapping))
            mapping = parsed["imu"]
            seen.append((mapping.pitch_offset, mapping.gyro_z_bias))
        self.assertEqual(len(set(seen)), 1, f"value moved across cycles: {seen}")
        # float32 storage, so compare at single precision, not exactly.
        self.assertAlmostEqual(mapping.pitch_offset, 5.9290123, places=5)
        self.assertAlmostEqual(mapping.gyro_z_bias, -0.413, places=6)

    def test_auto_capture_is_quantised_to_what_the_panel_shows(self):
        """The captured value must BE the displayed value, not round to it.

        Otherwise the device holds 5.929012 while the box reads 5.929, and the
        two only appear to agree because reconcile_field papers over the gap.
        Quantising at capture makes the whole loop a no-op with no held value
        at all, which is a stronger guarantee than the reconcile rule.
        """
        tilt = math.radians(5.9290123)
        raw = (math.sin(tilt), 0.0, math.cos(tilt))
        mapping = build_auto_mapping(
            18, "FRONT", "TOP", "FLU", accel_sensor=raw,
            use_manual_offset=True, use_manual_gyro_bias=True,
            gyro_bias=(-0.6449321, -0.5132777, 0.2164888))
        fields = mapping_to_fields(mapping)
        self.assertEqual(float(fields["pitch_offset"]), mapping.pitch_offset)
        self.assertEqual(float(fields["gyro_x_bias"]), mapping.gyro_x_bias)
        self.assertEqual(mapping_from_fields(fields, uid=mapping.uid), mapping)

        # Survives float32 storage: the panel form is unchanged after a write,
        # so re-sending is a no-op even without held.
        base = build_minimal_rxc()
        patched, parsed = patch_imu_mapping(base, mapping)
        held = parsed["imu"]
        self.assertEqual(mapping_to_fields(held)["pitch_offset"],
                         fields["pitch_offset"])
        blind = mapping_from_fields(mapping_to_fields(held), uid=held.uid)
        again, _ = patch_imu_mapping(patched, blind)
        self.assertEqual(self._imu_block_bytes(again),
                         self._imu_block_bytes(patched))

    def test_the_cycle_test_would_catch_a_writer_side_negation(self):
        """Proof the two tests above have teeth.

        Standing in for the bug: a writer that negates the offsets. The stored
        value then flips on every cycle, while mappings_match still passes,
        because it compares the device against the same negated expectation.
        """
        def bad_writer(data: bytes, mapping: ImuMapping):
            sent = replace(mapping, pitch_offset=-mapping.pitch_offset)
            return patch_imu_mapping(data, sent)

        data = build_minimal_rxc()
        mapping = self.CALIBRATED
        seen = []
        for _ in range(4):
            data, parsed = bad_writer(data, self._cycle(mapping))
            mapping = parsed["imu"]
            seen.append(round(mapping.pitch_offset, 4))
        self.assertGreater(len(set(seen)), 1, "sign flip went unnoticed")
        self.assertEqual(mappings_match(mapping, parsed["imu"]), [])


class ApplyConventionTests(unittest.TestCase):
    """The post-send sign check (imu_rxc.infer_apply_convention).

    The unit tests around level_offset cannot catch a sign convention error:
    they score level_offset's own output against mapping_preview_matrix, so
    flipping both still passes. Only a measurement can tell, which is what
    these cover — the arithmetic that reads it off before/after readings.
    """

    def test_effective_values_are_zero_when_flags_off(self):
        mapping = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                             frame="FLU", roll_offset=1.0, pitch_offset=5.9,
                             gyro_x_bias=0.19)
        self.assertEqual(effective_offsets(mapping), (0.0, 0.0, 0.0))
        self.assertEqual(effective_gyro_bias(mapping), (0.0, 0.0, 0.0))
        self.assertEqual(effective_offsets(None), (0.0, 0.0, 0.0))

    def test_effective_values_follow_the_flags(self):
        mapping = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                             frame="FLU", use_manual_offset=True,
                             roll_offset=0.922, pitch_offset=5.929,
                             use_manual_gyro_bias=True, gyro_x_bias=0.19)
        self.assertEqual(effective_offsets(mapping), (0.922, 5.929, 0.0))
        self.assertEqual(effective_gyro_bias(mapping), (0.19, 0.0, 0.0))

    HELD = ImuMapping(uid=1, x_plus_face="FRONT", z_plus_face="TOP",
                      frame="FLU", use_manual_offset=True,
                      roll_offset=0.922, pitch_offset=5.929,
                      use_manual_gyro_bias=True, gyro_x_bias=0.19)

    def test_deltas_are_changes_not_values(self):
        # Re-calibrating a device that already holds 5.929: only the change is
        # visible in the readings, so only the change may be scored.
        new = replace(self.HELD, pitch_offset=8.0, gyro_x_bias=0.25)
        offsets, bias = calibration_deltas(self.HELD, new)
        self.assertAlmostEqual(offsets[1], 8.0 - 5.929, places=6)
        self.assertAlmostEqual(bias[0], 0.06, places=6)
        self.assertAlmostEqual(offsets[0], 0.0, places=6)

    def test_deltas_from_an_uncalibrated_device_are_the_values(self):
        offsets, bias = calibration_deltas(None, self.HELD)
        self.assertAlmostEqual(offsets[1], 5.929, places=6)
        self.assertAlmostEqual(bias[0], 0.19, places=6)

    def test_turning_a_calibration_off_is_a_negative_delta(self):
        offsets, bias = calibration_deltas(
            self.HELD, replace(self.HELD, use_manual_offset=False,
                               use_manual_gyro_bias=False))
        self.assertAlmostEqual(offsets[1], -5.929, places=6)
        self.assertAlmostEqual(bias[0], -0.19, places=6)

    def test_editing_numbers_behind_an_unticked_box_is_no_change(self):
        parked = replace(self.HELD, use_manual_offset=False,
                         use_manual_gyro_bias=False)
        edited = replace(parked, pitch_offset=1.0, gyro_x_bias=9.0)
        offsets, bias = calibration_deltas(parked, edited)
        self.assertEqual(offsets, (0.0, 0.0, 0.0))
        self.assertEqual(bias, (0.0, 0.0, 0.0))

    def test_detects_a_device_that_adds(self):
        # Field case: 5.9 deg mount tilt, +5.929 written, parked pitch went to
        # 11.83 instead of ~0 because the build added it.
        check = infer_apply_convention(
            [("Orient PITCH", 5.90, 11.83, 5.929),
             ("Orient ROLL", -0.97, 0.09, 0.922)])
        self.assertEqual(check.convention, CONVENTION_ADDS)
        self.assertTrue(check.conclusive)
        self.assertTrue(check.worse)                  # pitch grew, not shrank
        self.assertIn("Orient PITCH", check.lines[0])

    def test_detects_a_device_that_subtracts(self):
        check = infer_apply_convention(
            [("Orient PITCH", 5.90, -0.03, 5.929),
             ("Orient ROLL", -0.97, -0.05, -0.922)])
        self.assertEqual(check.convention, CONVENTION_SUBTRACTS)
        self.assertFalse(check.worse)

    def test_doubled_gyro_bias_reads_as_additive(self):
        # Parked biases came back exactly doubled: (0.19, 0.15, -0.413) ->
        # (0.39, 0.32, -0.82). Rates, so no angle wrapping.
        check = infer_apply_convention(
            [("Gyro X", 0.19, 0.39, 0.19),
             ("Gyro Y", 0.15, 0.32, 0.15),
             ("Gyro Z", -0.413, -0.82, -0.413)],
            wrap=False, noise=0.05)
        self.assertEqual(check.convention, CONVENTION_ADDS)

    def test_small_change_is_inconclusive_not_a_guess(self):
        # 0.2 deg written cannot separate the conventions at 1 deg of noise.
        check = infer_apply_convention(
            [("Orient PITCH", 0.10, 0.30, 0.2)])
        self.assertEqual(check.convention, CONVENTION_UNKNOWN)
        self.assertFalse(check.conclusive)

    def test_moved_device_fits_neither_model(self):
        check = infer_apply_convention(
            [("Orient PITCH", 5.90, 40.0, 5.929)])
        self.assertEqual(check.convention, CONVENTION_UNKNOWN)
        self.assertIn("neither", check.summary)

    def test_delta_not_absolute_value_on_recalibration(self):
        # Device already held +5.929 and reads level; now +8.0 is written. A
        # subtracting device moves by the DELTA (-2.071), not by 8.
        check = infer_apply_convention(
            [("Orient PITCH", 0.0, -2.07, 8.0 - 5.929)])
        self.assertEqual(check.convention, CONVENTION_SUBTRACTS)

    def test_missing_readings_are_skipped(self):
        check = infer_apply_convention(
            [("Orient PITCH", None, 11.83, 5.929),
             ("Orient ROLL", -0.97, None, 0.922)])
        self.assertEqual(check.convention, CONVENTION_UNKNOWN)
        self.assertEqual(check.lines, ())

    def test_angles_wrap_at_180(self):
        # 179 + 5 lands at -176, which is 5 away, not 355.
        check = infer_apply_convention(
            [("Orient ROLL", 179.0, -176.0, 5.0)])
        self.assertEqual(check.convention, CONVENTION_ADDS)


if __name__ == "__main__":
    unittest.main()
