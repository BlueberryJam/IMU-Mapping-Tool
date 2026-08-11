"""
test_orientation.py - regression tests for the orientation maths.

Runs on any Python; no device and no DLL needed.

    py -m unittest test_orientation -v

These exist because two orientation bugs shipped and were only caught by
looking at the picture:

  * back-face culling was inverted (the projection put +Z away from the
    viewer while the cull assumed it pointed towards it), so the renderer drew
    the three FAR faces and discarded the near ones -- you saw the inside of
    the box, which reads as a merely "wonky" silhouette rather than an
    obvious failure;
  * the mesh pitched BACKWARDS, because gravity_angles() reports positive
    pitch for nose-up while orientation_matrix() rotated by rot_y(+pitch).
    Roll was correct throughout, which made it look plausible.

Both are invariant violations that a picture-free test catches instantly.
"""

from __future__ import annotations

import math
import unittest

import mesh3d as m
from imu_rxc import ImuMapping
from viewer import (CHIP_MOUNT, accel_stream_to_case, continuous_gravity_angles,
                    gravity_angles, unwrap_pitch_roll)

try:
    import gl_render
    _GL_AVAILABLE = True
except Exception:                                     # noqa: BLE001
    gl_render = None
    _GL_AVAILABLE = False

# A spread of orientations: axis-aligned, shallow, steep, and off-axis.
ACCEL_CASES = [
    (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
    (0.5, 0, 0.866), (0, 0.707, 0.707), (0.4, 0.4, 0.825),
    (0.6, -0.3, 0.74), (-0.35, 0.62, 0.7), (0.1, -0.95, 0.3),
]


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


class AttitudeFrame(unittest.TestCase):
    """orientation_matrix must be the inverse of gravity_angles."""

    def test_measured_vector_maps_to_a_single_world_direction(self):
        """The core invariant.

        attitude(gravity_angles(a)) @ a must give the SAME world vector for
        every a. If it does not, the mesh tilts the wrong way for some
        orientations -- which is exactly how the backwards-pitch bug hid.
        """
        results = []
        for accel in ACCEL_CASES:
            pitch, roll = gravity_angles(*accel)
            world = m.transform(m.orientation_matrix(pitch, roll, 0.0), accel)
            results.append(unit(world))

        for accel, world in zip(ACCEL_CASES, results):
            for axis, got, want in zip("xyz", world, (0.0, 0.0, 1.0)):
                self.assertAlmostEqual(
                    got, want, places=6,
                    msg=(f"accel {accel} mapped to {world}, expected "
                         f"(0,0,1); {axis} was {got:+.4f}"))

    def test_nose_up_pitches_the_model_nose_up(self):
        """Positive pitch must raise +X, not drop it (the shipped bug)."""
        pitch, roll = gravity_angles(0.5, 0.0, 0.866)   # ~30 deg nose up
        self.assertGreater(pitch, 0, "nose-up must report positive pitch")
        nose = m.transform(m.orientation_matrix(pitch, roll, 0.0), (1, 0, 0))
        self.assertGreater(
            nose[2], 0.1,
            f"nose-up device must raise the +X axis; got z={nose[2]:+.3f}")

    def test_roll_right_raises_the_correct_side(self):
        pitch, roll = gravity_angles(0.0, 0.707, 0.707)
        self.assertGreater(roll, 0)
        side = m.transform(m.orientation_matrix(pitch, roll, 0.0), (0, 1, 0))
        self.assertGreater(side[2], 0.1,
                           f"got z={side[2]:+.3f}")

    def test_level_device_is_identity(self):
        matrix = m.orientation_matrix(*gravity_angles(0, 0, 1), 0.0)
        for row in range(3):
            for col in range(3):
                self.assertAlmostEqual(matrix[row][col],
                                       1.0 if row == col else 0.0, places=9)


class RotationArcs(unittest.TestCase):
    """Each arc must sweep the same way its axis physically moves.

    The pitch arc originally swept +Z -> +X while the model rotated +X -> +Z,
    so the body pitched nose-up while its arc ran nose-down. It read as the
    firmware reporting an inverted pitch when the firmware was correct.
    """

    @staticmethod
    def arc_point(u, v, angle):
        rad = math.radians(angle)
        return tuple(u[i] * math.cos(rad) + v[i] * math.sin(rad)
                     for i in range(3))

    def test_arc_endpoint_lands_on_its_body_axis(self):
        # (name, arc u, arc v, the body axis the arc tracks, angle setter)
        cases = (
            ("roll", (0, 1, 0), (0, 0, 1), (0, 1, 0),
             lambda a: (0.0, a, 0.0)),          # (pitch, roll, yaw)
            ("pitch", (1, 0, 0), (0, 0, 1), (1, 0, 0),
             lambda a: (a, 0.0, 0.0)),
            ("yaw", (1, 0, 0), (0, 1, 0), (1, 0, 0),
             lambda a: (0.0, 0.0, a)),
        )
        for name, u, v, axis, angles in cases:
            for angle in (-70.0, -25.0, 15.0, 40.0, 88.0):
                pitch, roll, yaw = angles(angle)
                matrix = m.orientation_matrix(pitch, roll, yaw)
                moved = m.transform(matrix, axis)
                drawn = self.arc_point(u, v, angle)
                for component, (got, want) in enumerate(zip(drawn, moved)):
                    self.assertAlmostEqual(
                        got, want, places=6,
                        msg=(f"{name} arc at {angle} deg: component "
                             f"{'xyz'[component]} drawn {got:+.4f} but the "
                             f"body axis is at {want:+.4f} -- the arc sweeps "
                             "the wrong way"))

    @unittest.skipUnless(_GL_AVAILABLE, "PyOpenGL not installed")
    def test_renderer_uses_the_verified_bases(self):
        """The bases above must be the ones gl_render actually ships."""
        import inspect

        source = inspect.getsource(gl_render.GLView._draw_rotation_arcs)
        self.assertIn("(pitch, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)", source,
                      "pitch arc basis changed; re-verify against the model")
        self.assertIn("(roll, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)", source,
                      "roll arc basis changed; re-verify against the model")


class StreamToCaseFrame(unittest.TestCase):
    """The live accel must reach the enclosure frame however it was configured.

    The logger transforms the stream two different ways, and the mesh is drawn
    in the enclosure frame, so getting either case wrong tilts the model by
    90 or 180 degrees while the device sits still. Both cases below are
    measured values from REX03_A1_B014_SN0004248 (fw 3.89.10 RC).
    """

    AIR = CHIP_MOUNT["air"]
    BACK_RIGHT = ImuMapping(uid=67, x_plus_face="BACK", z_plus_face="RIGHT",
                            frame="FLU")
    DEFAULTS = ImuMapping(uid=67, x_plus_face="DEFAULT",
                          z_plus_face="DEFAULT", frame="FLU")

    def test_remapped_stream_reaches_the_enclosure_frame(self):
        """Flat with BACK/RIGHT: 1 g on -Y in, 1 g on +Z out."""
        case = accel_stream_to_case((-0.0090, -1.0150, -0.0217),
                                    self.BACK_RIGHT, self.AIR)
        self.assertAlmostEqual(case[2], 1.015, places=3)
        self.assertLess(max(abs(case[0]), abs(case[1])), 0.05)

    def test_default_stream_still_needs_the_chip_mount(self):
        """Flat with DEFAULT: raw chip axes, already 1 g on +Z."""
        case = accel_stream_to_case((-0.0168, 0.0059, 1.0153),
                                    self.DEFAULTS, self.AIR)
        self.assertAlmostEqual(case[2], 1.015, places=3)
        self.assertLess(max(abs(case[0]), abs(case[1])), 0.05)

    def test_default_connector_lift_tilts_the_front_face(self):
        """Lifting the connector must tilt FRONT (+X), not LEFT (+Y).

        With DEFAULT the logger streams chip axes, and the AIR's chip sits
        -90 deg about Z from the box: the connector end reads on Accel +Y.
        Skipping CHIP_MOUNT here is exactly the "lift the connector and the
        left side rises" report from the bench.
        """
        tilt = math.radians(30.0)
        chip = (0.0, math.sin(tilt), math.cos(tilt))   # connector end lifted
        case = accel_stream_to_case(chip, self.DEFAULTS, self.AIR)
        self.assertAlmostEqual(case[0], math.sin(tilt), places=6)  # FRONT
        self.assertAlmostEqual(case[1], 0.0, places=6)             # not LEFT

    def test_rexgen2_stream_is_untouched_when_not_remapped(self):
        """No mount on the ReXgen 2: chip and enclosure already agree."""
        sample = (0.12, -0.34, 0.93)
        self.assertEqual(
            accel_stream_to_case(sample, self.DEFAULTS, CHIP_MOUNT["rexgen2"]),
            sample)


class GravityAttitude(unittest.TestCase):
    """Attitude from the accel vector must work at EVERY orientation.

    Euler pitch/roll is singular at +/-90 deg pitch: stood on end, roll is
    atan2 of two noise-level components and the model tumbles while the device
    is held still. These tests pin the vector-based path that replaced it.
    """

    POSES = [
        (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
        (0.9853, 0.0976, 0.0966),      # measured, device stood on end
        (0.7, 0.7, 0.1), (0.999, 0.001, 0.001), (-0.999, 0.002, -0.001),
        (0.5, -0.5, 0.707), (0.02, 0.02, -0.999),
    ]

    def test_measured_up_maps_to_world_up(self):
        for accel in self.POSES:
            matrix = m.orientation_from_gravity(accel)
            self.assertIsNotNone(matrix, f"no matrix for {accel}")
            got = m.transform(matrix, unit(accel))
            for axis, (value, want) in enumerate(zip(got, (0.0, 0.0, 1.0))):
                self.assertAlmostEqual(
                    value, want, places=6,
                    msg=(f"accel {accel} mapped to {got}; "
                         f"{'xyz'[axis]} was {value:+.6f}"))

    def test_result_is_a_rotation(self):
        """Orthonormal with +1 determinant -- no scaling, shearing or flip."""
        for accel in self.POSES:
            matrix = m.orientation_from_gravity(accel)
            for row in range(3):
                length = math.sqrt(sum(c * c for c in matrix[row]))
                self.assertAlmostEqual(length, 1.0, places=6,
                                       msg=f"row {row} not unit for {accel}")
            det = (
                matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
                - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
                + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]))
            self.assertAlmostEqual(det, 1.0, places=6,
                                   msg=f"determinant {det} for {accel}")

    def test_stable_where_euler_is_not(self):
        """One accel LSB near vertical must not swing the mesh."""
        base = (0.9853, 0.0966, 0.0966)
        nudged = (0.9853, 0.0976, 0.0966)     # one LSB on Y

        euler_swing = abs(
            math.degrees(math.atan2(nudged[1], nudged[2]))
            - math.degrees(math.atan2(base[1], base[2])))

        seed = m.orientation_from_gravity(base)
        first = m.transform(seed, (1, 0, 0))
        second = m.transform(m.orientation_from_gravity(nudged, seed), (1, 0, 0))
        vector_swing = math.degrees(math.acos(
            max(-1.0, min(1.0, sum(a * b for a, b in zip(first, second))))))

        self.assertGreater(euler_swing, 0.2,
                           "expected Euler roll to be ill-conditioned here")
        self.assertLess(vector_swing, euler_swing / 5.0,
                        f"vector method swung {vector_swing:.3f} deg against "
                        f"Euler's {euler_swing:.3f} -- no better conditioned")

    def test_zero_vector_is_rejected(self):
        self.assertIsNone(m.orientation_from_gravity((0.0, 0.0, 0.0)))

    # Tilts with BOTH X and Y components. Single-axis sweeps are useless here:
    # the shortest-arc rotation introduces no twist for a pure roll or a pure
    # pitch, so a one-axis test passes against the broken implementation. The
    # heading drift only appears once the tilt is combined -- on the measured
    # reading (0.7906, 0.609, 0.021) the old code invented -50.8 deg of yaw.
    MIXED_TILTS = [
        (0.5, 0.5, 0.707),
        (0.7906, 0.6090, 0.0210),      # measured on the AIR
        (0.3, 0.6, 0.74),
        (0.6, -0.4, 0.69),
        (0.1, 0.9, 0.42),
        (-0.45, 0.55, 0.70),
        (0.2, -0.8, 0.56),
    ]

    @staticmethod
    def heading_of(matrix, axis=(0, 1, 0)) -> float:
        world = m.transform(matrix, axis)
        return math.degrees(math.atan2(world[0], world[1]))

    def test_noise_does_not_produce_yaw(self):
        """A device held still must not yaw, whatever noise the accel has.

        This is the property that actually matters and the one that kept
        breaking. Measured samples from a stationary AIR stood on its -X end,
        replayed through the real feedback loop: the broken build swung heading
        8.5 deg across these five samples.
        """
        logged = [(-1.0028, 0.0044, 0.0434), (-1.0024, 0.0049, 0.0429),
                  (-1.0087, 0.0039, 0.0439), (-1.0058, 0.0059, 0.0425),
                  (-1.0067, -0.0005, 0.0449)]
        previous, headings = None, []
        for accel in logged:
            previous = m.orientation_from_gravity(accel, previous)
            headings.append(self.heading_of(previous))
        spread = max(headings) - min(headings)
        self.assertLess(
            spread, 0.1,
            f"heading moved {spread:.3f} deg on a stationary device "
            f"({[round(h, 3) for h in headings]})")

    def test_near_tie_does_not_jump(self):
        """Two nearly-equal accel components must not flip the reference.

        Choosing the least-gravity-aligned body axis is well conditioned but
        its CHOICE is unstable at a tie -- it jumped heading 11 deg between
        consecutive samples. Temporal continuity has no such boundary.
        """
        previous = None
        headings = []
        for accel in ((0.9853, 0.0966, 0.0966), (0.9853, 0.0976, 0.0966),
                      (0.9853, 0.0966, 0.0976), (0.9853, 0.0971, 0.0971)):
            previous = m.orientation_from_gravity(accel, previous)
            headings.append(self.heading_of(previous))
        spread = max(headings) - min(headings)
        self.assertLess(spread, 0.5,
                        f"heading jumped {spread:.3f} deg across a near-tie")

    def test_tilting_barely_accumulates_yaw(self):
        """A closed tilt sweep should return the heading to near where it began.

        KNOWN LIMIT, not a bug being hidden: matching yaw to the previous frame
        is a first-order step, so a little heading drift accumulates and it
        scales with STEP SIZE -- 2.6 deg at 5 deg steps, 0.26 deg at 0.5 deg
        steps, i.e. it vanishes as the sampling gets finer rather than being
        genuine holonomy. At 30 fps the frame-to-frame change is far smaller
        than the 0.5 deg used here, so the real drift is well under this bound.
        Yaw is unobservable without a heading source anyway, so an arbitrary
        slow drift costs nothing; a device held still not yawing is what
        matters, and test_noise_does_not_produce_yaw covers that.
        """
        previous = m.orientation_from_gravity((0.0, 0.0, 1.0))
        start = self.heading_of(previous)

        steps = [i * 0.5 for i in range(120)]
        for angle in steps + list(reversed(steps)):
            radians = math.radians(angle)
            accel = (math.sin(radians) * 0.7, math.sin(radians) * 0.7,
                     math.cos(radians))
            previous = m.orientation_from_gravity(accel, previous)

        drift = abs(self.heading_of(previous) - start)
        self.assertLess(
            drift, 0.5,
            f"heading drifted {drift:.3f} deg over a closed sweep at 0.5 deg "
            "steps -- larger than discretisation alone explains")


class MeshAttitudeThroughVertical(unittest.TestCase):
    """A 360 deg pitch flip must not snap the mesh.

    Euler roll = atan2(ay, az) jumps by ~180 deg as pitch crosses +/-90.
    Observed in viewer_debug.log: host roll went -15 -> -176 while pitch was
    +88 during a flip. The mesh must use orientation_from_gravity instead.
    """

    def test_pitch_flip_keeps_body_axes_continuous(self):
        """Replay a full pitch-over; consecutive frames must not jump."""
        previous = None
        # Pitch from 0 to 360 about Y: accel = (sin, 0, cos).
        for step in range(0, 361, 5):
            radians = math.radians(step)
            accel = (math.sin(radians), 0.0, math.cos(radians))
            matrix = m.attitude_with_yaw(accel, 0.0, previous)
            self.assertIsNotNone(matrix)
            # +Y must stay on world +Y through a pure pitch (yaw stays 0).
            # Do NOT check atan2 of body-+X azimuth past vertical: once +X has
            # tipped past upright its horizontal projection points backward and
            # that formula spuriously reports +/-180 even though +Y is fine.
            body_y = m.transform(matrix, (0, 1, 0))
            self.assertGreater(
                body_y[1], 0.95,
                f"body +Y left world +Y at pitch {step}: {body_y}")
            if previous is not None:
                for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    prev_v = m.transform(previous, axis)
                    curr_v = m.transform(matrix, axis)
                    dot = max(-1.0, min(1.0,
                                        sum(a * b for a, b in zip(prev_v, curr_v))))
                    angle = math.degrees(math.acos(dot))
                    self.assertLess(
                        angle, 20.0,
                        f"at pitch {step} deg body {axis} jumped {angle:.1f} deg "
                        f"between frames -- Euler singularity leaked into mesh")
            previous = matrix

    def test_euler_path_does_snap_through_vertical(self):
        """Guard: the bug we are avoiding is still what Euler does."""
        rolls = []
        for step in (80, 85, 90, 95, 100):
            radians = math.radians(step)
            accel = (math.sin(radians), 0.02, math.cos(radians))
            _pitch, roll = gravity_angles(*accel)
            rolls.append(roll)
        # Across the vertical, Euler roll must change by a large amount.
        self.assertGreater(max(rolls) - min(rolls), 90.0)

    def test_unwrap_continues_pitch_past_vertical(self):
        """Display pitch must keep climbing through +/-90, not fold back.

        Replays the pure-Y pitch-over from the log: principal Euler stalls
        near 90 and dumps the rest into roll; unwrap_pitch_roll recovers the
        true pitch so the arcs / P-R label can show 95, 100, ...
        """
        prev_p = prev_r = None
        continuous = []
        for step in range(0, 181, 5):
            radians = math.radians(step)
            accel = (math.sin(radians), 0.0, math.cos(radians))
            pitch, roll = gravity_angles(*accel)
            pitch, roll = unwrap_pitch_roll(pitch, roll, prev_p, prev_r)
            continuous.append(pitch)
            prev_p, prev_r = pitch, roll

        self.assertGreater(max(continuous), 90.0,
                           "unwrapped pitch never left the [-90, 90] trap")
        self.assertGreater(continuous[-1], 170.0,
                           f"ended at {continuous[-1]:.1f}, expected ~180")
        # Monotonic through the singularity (no fold-back spike).
        for i in range(1, len(continuous)):
            self.assertGreaterEqual(
                continuous[i] + 1e-6, continuous[i - 1],
                f"pitch folded back at step {i * 5}: "
                f"{continuous[i - 1]:.1f} -> {continuous[i]:.1f}")

    def test_continuous_gravity_angles_past_vertical(self):
        """atan2(ax, az) pitch keeps climbing; roll stays near 0."""
        prev = None
        pitches = []
        for step in range(0, 181, 5):
            radians = math.radians(step)
            accel = (math.sin(radians), 0.01, math.cos(radians))
            pitch, roll = continuous_gravity_angles(*accel, prev)
            pitches.append(pitch)
            self.assertLess(abs(roll), 5.0,
                            f"roll flipped to {roll:.1f} at pitch step {step}")
            prev = pitch
        self.assertGreater(pitches[-1], 170.0)
        for i in range(1, len(pitches)):
            self.assertGreaterEqual(pitches[i] + 1e-6, pitches[i - 1])

    def test_unwrap_matches_logged_flip_samples(self):
        """The accel samples from viewer_debug.log around the -90 tip."""
        samples = [
            (-1.0072, +0.0044, +0.0366),   # ~-88
            (-1.0067, +0.0029, +0.0010),   # ~-90
            (-0.9755, +0.0049, -0.2186),   # past vertical
        ]
        prev_p = prev_r = None
        pitches = []
        for accel in samples:
            pitch, roll = gravity_angles(*accel)
            pitch, roll = unwrap_pitch_roll(pitch, roll, prev_p, prev_r)
            pitches.append(pitch)
            prev_p, prev_r = pitch, roll
        self.assertLess(pitches[0], -85.0)
        self.assertLess(pitches[2], -95.0,
                        f"past-vertical sample stayed at {pitches[2]:.1f} "
                        "(principal fold) instead of continuing past -90")
        self.assertLess(pitches[2], pitches[1],
                        "pitch should keep decreasing through the tip")

    def test_no_mesh_flip_at_pitch_90(self):
        """Body +Y must not reverse when pitching through vertical.

        attitude_with_yaw used to force yaw from body-+X azimuth every frame.
        At pitch +/-90 that azimuth is noise, and the correction spun the mesh
        ~180 deg about Z -- the flip seen during a 360 pitch-over.
        """
        previous = None
        for step in range(0, 361, 1):
            radians = math.radians(step)
            accel = (math.sin(radians), 0.002, math.cos(radians))
            matrix = m.attitude_with_yaw(accel, 0.0, previous)
            if previous is not None:
                prev_y = m.transform(previous, (0, 1, 0))
                curr_y = m.transform(matrix, (0, 1, 0))
                dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(prev_y, curr_y))))
                angle = math.degrees(math.acos(dot))
                self.assertLess(
                    angle, 15.0,
                    f"at pitch {step} deg body +Y jumped {angle:.1f} deg "
                    f"-- yaw lock singularity at vertical")
            previous = matrix

    def test_yaw_stays_locked_after_tumble(self):
        """No heading source => yaw settles to 0 when upright again.

        During the tumble yaw may wander (gravity cannot observe it). Once
        the device is back level, attitude_with_yaw slews heading back to 0
        (not a hard snap -- ReXgen 2 can carry ~180 deg of temporal yaw).
        """
        previous = None
        for step in range(0, 360, 7):
            radians = math.radians(step)
            accel = (math.sin(radians) * 0.7, math.sin(radians) * 0.5,
                     math.cos(radians))
            previous = m.attitude_with_yaw(accel, 0.0, previous)

        # Enough upright frames to cover a worst-case ~180 deg settle.
        frames = int(math.ceil(180.0 / m.YAW_SETTLE_DEG)) + 2
        for _ in range(frames):
            previous = m.attitude_with_yaw((0.0, 0.0, 1.0), 0.0, previous)
        final_yaw = math.degrees(math.atan2(previous[1][0], previous[0][0]))
        self.assertAlmostEqual(final_yaw, 0.0, places=6)

    def test_upright_yaw_settles_without_slam(self):
        """Returning level must not jump more than YAW_SETTLE_DEG per frame."""
        previous = None
        for step in range(0, 181, 2):
            radians = math.radians(step)
            # Pure pitch-over: ReXgen 2 path that piles up ~180 deg of yaw.
            previous = m.attitude_with_yaw(
                (math.sin(radians), 0.01, math.cos(radians)), 0.0, previous)

        before = math.degrees(math.atan2(previous[1][0], previous[0][0]))
        after_m = m.attitude_with_yaw((0.0, 0.0, 1.0), 0.0, previous)
        after = math.degrees(math.atan2(after_m[1][0], after_m[0][0]))
        delta = abs((after - before + 180.0) % 360.0 - 180.0)
        self.assertLessEqual(
            delta, m.YAW_SETTLE_DEG + 0.05,
            f"upright settle jumped {delta:.1f} deg in one frame "
            f"(from {before:.1f} to {after:.1f})")

    def test_live_heading_is_applied(self):
        matrix = m.attitude_with_yaw((0.0, 0.0, 1.0), 35.0, None)
        yaw = math.degrees(math.atan2(matrix[1][0], matrix[0][0]))
        self.assertAlmostEqual(yaw, 35.0, places=6)

    @unittest.skipUnless(_GL_AVAILABLE, "PyOpenGL not installed")
    def test_renderer_accepts_attitude_matrix(self):
        import inspect

        source = inspect.getsource(gl_render.GLView._render_scene)
        self.assertIn("attitude_matrix", source,
                      "GL path stopped using the singularity-free matrix")
        self.assertIn("_mult_matrix", source)


class Culling(unittest.TestCase):
    """A closed convex box must never show all or none of its faces."""

    @staticmethod
    def visible_faces(mesh, matrix):
        world = [m.transform(matrix, v) for v in mesh.verts]
        count = 0
        for indices, _colour in mesh.faces:
            pts = [world[i] for i in indices]
            normal = m.normalise(m.cross(m.sub(pts[1], pts[0]),
                                         m.sub(pts[2], pts[0])))
            if normal[2] > 0.02:
                count += 1
        return count

    def test_single_box_shows_one_to_three_faces(self):
        renderer = m.Renderer(None)
        box = m.Mesh()
        box.add_box((0, 0, 0), (2, 2, 2), "#3f7fbf")
        for azimuth in range(0, 360, 15):
            for elevation in (-160, -120, -90, -68, -40, -20):
                renderer.azimuth, renderer.elevation = azimuth, elevation
                renderer._update_view()
                matrix = m.mat_mul(renderer.view,
                                   m.orientation_matrix(0, 0, 0))
                seen = self.visible_faces(box, matrix)
                self.assertTrue(
                    1 <= seen <= 3,
                    f"az={azimuth} el={elevation}: {seen} faces visible; "
                    "0 means inside-out, >3 means culling is off")

    def test_top_face_visible_from_above(self):
        """Guards the projection sign that inverted the cull."""
        renderer = m.Renderer(None)
        box = m.Mesh()
        box.add_box((0, 0, 0), (2, 2, 2), "#3f7fbf")
        matrix = m.mat_mul(renderer.view, m.orientation_matrix(0, 0, 0))
        world = [m.transform(matrix, v) for v in box.verts]
        indices = box.faces[0][0]                      # +Z top face
        pts = [world[i] for i in indices]
        normal = m.normalise(m.cross(m.sub(pts[1], pts[0]),
                                     m.sub(pts[2], pts[0])))
        self.assertGreater(
            normal[2], 0,
            "default camera looks down, so the top face must be visible")

    def test_nearer_geometry_projects_larger(self):
        renderer = m.Renderer(None)
        near = renderer.project((1, 0, 2), 400, 300)
        far = renderer.project((1, 0, -2), 400, 300)
        self.assertGreater(abs(near[0] - 200), abs(far[0] - 200))
        self.assertLess(near[2], far[2], "+Z must be nearer the camera")


class Camera(unittest.TestCase):
    def test_zoom_and_elevation_clamp(self):
        renderer = m.Renderer(None)
        for _ in range(50):
            renderer.zoom_by(2.0)
        self.assertLessEqual(renderer.zoom, m.Renderer.ZOOM_LIMITS[1])
        for _ in range(100):
            renderer.zoom_by(0.5)
        self.assertGreaterEqual(renderer.zoom, m.Renderer.ZOOM_LIMITS[0])

        low, high = m.Renderer.ELEVATION_LIMITS
        for _ in range(200):
            renderer.orbit(0, -10)
        self.assertGreaterEqual(renderer.elevation, low)
        for _ in range(200):
            renderer.orbit(0, 10)
        self.assertLessEqual(renderer.elevation, high)

    def test_grid_ignores_device_attitude(self):
        """The floor must stay level while the device tilts against it."""
        class Recorder:
            def __init__(self):
                self.lines = []

            def create_line(self, *a, **k):
                self.lines.append(a)

            def create_polygon(self, *a, **k):
                pass

            def create_text(self, *a, **k):
                pass

        renderer = m.Renderer(Recorder())
        renderer._draw_grid(600, 400)
        first = list(renderer.canvas.lines)

        renderer.canvas = Recorder()
        renderer._draw_grid(600, 400)
        self.assertEqual(first, renderer.canvas.lines)


class GridPlane(unittest.TestCase):
    """Grid must cut through the model origin, not float under the body."""

    def test_grid_z_is_origin_plane(self):
        self.assertEqual(m.Renderer.GRID_Z, 0.0)

    @unittest.skipUnless(_GL_AVAILABLE, "PyOpenGL not installed")
    def test_gl_grid_uses_origin_plane(self):
        import inspect
        source = inspect.getsource(gl_render.GLView._draw_grid)
        self.assertIn("z = 0.0", source)
        self.assertNotIn("floor_z", source)
        self.assertNotIn("model_size", source)


class AttitudeResolution(unittest.TestCase):
    """Device pitch/roll must not be confused with the gyro triple."""

    @staticmethod
    def _stats(values):
        from live_imu import ChannelStats
        out = {}
        for uid, value in values.items():
            stat = ChannelStats(uid)
            for _ in range(10):
                stat.push(value)
            out[uid] = stat
        return out

    def test_structural_wins_even_when_values_disagree(self):
        """Motion lag must not reject accel+7/8/9 or fall through to gyros.

        Reproduced from viewer_debug.log: during a tilt the fused attitude
        trailed raw gravity by ~20 deg, re-resolution then locked onto
        Gyro Y/Z (19/20) and the mesh jittered from noise at rest.
        """
        from live_imu import resolve_attitude

        # AIR layout at rest-ish accel, but device attitude still catching up
        # from a previous pose (large error vs gravity-derived angles).
        # Gyros sit near the gravity-derived pitch/roll so value-matching
        # would prefer them if allowed to run.
        host_pitch, host_roll = -24.0, -0.3
        stats = self._stats({
            14: -0.406, 15: -0.005, 16: 0.914,   # accel ~ host_pitch
            17: 1.0,                               # IMPACT
            18: 0.1, 19: host_pitch, 20: host_roll,  # gyros look "perfect"
            21: -3.5, 22: -0.1, 23: 0.0,         # real attitude, lagging
        })
        found = resolve_attitude(stats, (14, 15, 16))
        self.assertIsNotNone(found)
        self.assertEqual(found["pitch"], 21)
        self.assertEqual(found["roll"], 22)
        self.assertEqual(found["yaw"], 23)
        self.assertTrue(found["structural"])

    def test_adjacent_fallback_skips_gyro_block(self):
        """Without structural UIDs, IMPACT/gyro slots must still be excluded."""
        from live_imu import resolve_attitude

        # Only accel + gyros streaming -- no 21/22/23. Gyros match gravity
        # closely; must not be accepted as attitude.
        stats = self._stats({
            14: 0.0, 15: 0.0, 16: 1.0,
            17: 1.0,
            18: 0.0, 19: 0.0, 20: 0.0,
        })
        found = resolve_attitude(stats, (14, 15, 16))
        self.assertIsNone(found)


if __name__ == "__main__":
    unittest.main(verbosity=2)
