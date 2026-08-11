"""
mesh3d.py - tiny software 3D renderer for a Tkinter Canvas. No dependencies.

Deliberately self-contained: pure Python + tkinter, no numpy, no matplotlib.
The whole point is that this module can be lifted into a 32-bit embedded window
without dragging a scientific stack along. Nothing here imports tkinter either
-- it only emits polygon/line draw calls -- so it can be retargeted at another
canvas (GDI, Qt, a web canvas) by reimplementing the four `draw_*` calls.

Pipeline: model verts -> rotate -> perspective project -> painter's algorithm
(sort by depth, far first) -> flat-shaded polygons.

Coordinate convention (device frame, matching the IMU axes):
    +X forward (out of the connector end)
    +Y left
    +Z up
"""

from __future__ import annotations

import math
import os

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _perspective_coeffs(dest, source):
    """8 coeffs mapping dest (x,y) -> source (u,v) for PIL Image.PERSPECTIVE."""
    a = []
    for (dx, dy), (sx, sy) in zip(dest, source):
        a.append([dx, dy, 1, 0, 0, 0, -sx * dx, -sx * dy, sx])
        a.append([0, 0, 0, dx, dy, 1, -sy * dx, -sy * dy, sy])
    n = 8
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[pivot] = a[pivot], a[col]
        div = a[col][col] or 1e-12
        for j in range(col, n + 1):
            a[col][j] /= div
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            for j in range(col, n + 1):
                a[row][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


# ------------------------------------------------------------------ maths ---

def rot_x(deg: float) -> Mat3:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((1, 0, 0), (0, c, -s), (0, s, c))


def rot_y(deg: float) -> Mat3:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((c, 0, s), (0, 1, 0), (-s, 0, c))


def rot_z(deg: float) -> Mat3:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((c, -s, 0), (s, c, 0), (0, 0, 1))


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def transform(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def normalise(v: Vec3) -> Vec3:
    length = math.sqrt(dot(v, v))
    if length < 1e-9:
        return (0.0, 0.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def orientation_from_gravity(accel: Vec3,
                             previous: Mat3 | None = None) -> Mat3 | None:
    """Attitude straight from the accelerometer vector -- no Euler angles.

    WHY NOT PITCH/ROLL
        Euler angles are singular at +/-90 deg pitch. Stand the device on end
        and roll = atan2(ay, az) is the arctangent of two noise-level numbers:
        with ay=0.0976, az=0.0966 it reports 45 deg, which is meaningless, and
        at exactly vertical it is undefined. Driving the mesh from that makes
        the model tumble while the device is held still -- classic gimbal lock.

        The measured vector itself has no such problem: (0.985, 0.098, 0.097)
        is perfectly stable. So this builds the shortest-arc rotation that
        takes the device's measured "up" onto world up, which is well defined
        at every attitude except exactly inverted, and is handled there too.

        Gravity cannot observe rotation about the vertical, so yaw is left at
        zero -- that is a real limit of the measurement, not of this function.
    """
    up = normalise(accel)
    if up == (0.0, 0.0, 0.0):
        return None

    # Any rotation taking `up` onto world up is valid -- they form a
    # one-parameter family differing only by yaw. Something must choose one,
    # and THREE ways of choosing have now been wrong:
    #
    #   1. Shortest arc. Minimal, but its axis swings with the tilt direction,
    #      so heading drifts: the model yaws when only pitch and roll moved.
    #   2. Pinning body +X's azimuth. Fine while +X is horizontal, but a
    #      VERTICAL axis has no azimuth -- stood on its X end this divided by
    #      sqrt(1-ux^2) = 0.044 and amplified noise 22x into heading. Measured
    #      on the AIR: 8.5 deg of yaw with the device sitting still.
    #   3. Pinning whichever body axis is least aligned with gravity. Well
    #      conditioned, but the CHOICE flips when two components are nearly
    #      equal, jumping heading 11 deg between consecutive samples.
    #
    # There is no continuous fix by construction: a smooth choice over the
    # whole sphere does not exist (hairy ball theorem), so any fixed rule has a
    # singularity somewhere. The way out is TEMPORAL -- pick the yaw closest to
    # the previous frame. Held still, nothing moves. Tilted, it follows
    # smoothly. There is no fixed bad spot because the reference travels with
    # the device.
    #
    # `previous` is the last matrix returned; pass it back in each frame. With
    # None (the first frame) the shortest arc is used to seed it.
    base = _shortest_arc_to_up(up)
    if base is None:
        return None
    if previous is None:
        return base

    # Yaw that best aligns `base` with `previous`: extract the rotation about
    # world Z from previous @ base^T.
    delta = mat_mul(previous, _transpose(base))
    angle = math.atan2(delta[1][0], delta[0][0])
    return mat_mul(rot_z(math.degrees(angle)), base)


# Max degrees of yaw correction per frame when settling back to 0 with no
# magnetometer. A hard snap looked fine on the AIR but the ReXgen 2 drives
# sensor +X through vertical and can pick up ~180 deg of temporal yaw --
# slamming that to 0 in one frame is the "snap back" seen on that unit. Slew
# instead; live heading still locks hard every frame.
#
# (The AIR was once thought to differ because of a -90 deg chip mount. It does
# not: that reading came from a face-remapped accel stream, not the PCB.)
YAW_SETTLE_DEG = 6.0


def attitude_with_yaw(accel: Vec3, yaw_deg: float = 0.0,
                     previous: Mat3 | None = None) -> Mat3 | None:
    """Gravity-based attitude with yaw locked to an explicit value.

    Tilt (the two degrees of freedom gravity can see) comes from the
    accelerometer and stays continuous through vertical via the temporal
    match in orientation_from_gravity. Rotation about world up is NOT
    inferred from gravity -- it is exactly `yaw_deg` when a heading source
    is live.

    When yaw_deg is 0 (no magnetometer -- the current hardware case), yaw is
    NOT forced every frame from body-+X azimuth. That azimuth is singular at
    pitch +/-90 (body +X vertical): atan2 of noise spins the mesh ~180 deg
    about Z and reads as a flip. Observed in viewer_debug.log during a 360
    pitch-over. Instead the temporally continuous yaw from
    orientation_from_gravity is kept while tumbling, and slewed back toward 0
    once the device is safely upright again (body +X horizontal, +Z up).
    """
    base = orientation_from_gravity(accel, previous)
    if base is None:
        return None

    xx, xy = base[0][0], base[1][0]
    x_horiz = math.hypot(xx, xy)
    up = normalise(accel)
    upright = up[2] > 0.90 and x_horiz > 0.5
    has_heading = abs(yaw_deg) >= 1e-9

    if not has_heading and not upright:
        # No heading, and not safely level: keep temporal yaw.
        return base

    if x_horiz > 1e-9:
        current_yaw = math.degrees(math.atan2(xy, xx))
    else:
        # +X vertical -- fall back to +Y azimuth (at yaw 0, +Y -> world +Y).
        yx, yy = base[0][1], base[1][1]
        if math.hypot(yx, yy) < 1e-9:
            return base
        current_yaw = math.degrees(math.atan2(yy, yx)) - 90.0

    error = (yaw_deg - current_yaw + 180.0) % 360.0 - 180.0
    if not has_heading:
        # Soft settle toward 0 -- avoids the ReXgen 2 upright slam.
        if abs(error) > YAW_SETTLE_DEG:
            error = math.copysign(YAW_SETTLE_DEG, error)
    return mat_mul(rot_z(error), base)


def _transpose(m: Mat3) -> Mat3:
    return ((m[0][0], m[1][0], m[2][0]),
            (m[0][1], m[1][1], m[2][1]),
            (m[0][2], m[1][2], m[2][2]))


def _shortest_arc_to_up(up: Vec3) -> Mat3 | None:
    """Minimal rotation taking `up` onto world +Z. Used only as a seed."""
    target = (0.0, 0.0, 1.0)
    axis = cross(up, target)
    cosine = dot(up, target)
    sine = math.sqrt(dot(axis, axis))
    if sine < 1e-9:
        if cosine > 0.0:
            return IDENTITY
        return ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))

    x, y, z = axis
    skew = ((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0))
    factor = (1.0 - cosine) / (sine * sine)
    return tuple(
        tuple((1.0 if r == c else 0.0) + skew[r][c]
              + sum(skew[r][k] * skew[k][c] for k in range(3)) * factor
              for c in range(3))
        for r in range(3))                              # type: ignore[return-value]


def orientation_matrix(pitch: float, roll: float, yaw: float = 0.0) -> Mat3:
    """Device attitude from pitch/roll/yaw in degrees.

    Composed Z(yaw) * Y(-pitch) * X(roll).

    NOTE THE NEGATED PITCH. gravity_angles() defines
        pitch = atan2(ax, hypot(ay, az))
    so a nose-up device reports POSITIVE pitch. Rotating the mesh by
    rot_y(+pitch) tips it the opposite way -- the model pitched backwards while
    roll behaved correctly, which is easy to miss because roll looks right and
    small pitches look merely "a bit off".

    The invariant that catches it: this matrix maps the measured accelerometer
    vector into the world frame, so `orientation_matrix(*gravity_angles(a)) @ a`
    must yield the SAME world vector (0, 0, +1) for every possible `a`. With
    rot_y(+pitch) it does not. There is a regression test for exactly this.
    """
    return mat_mul(rot_z(yaw), mat_mul(rot_y(-pitch), rot_x(roll)))


# ------------------------------------------------------------------ colour ---

def shade(hex_colour: str, factor: float) -> str:
    """Scale an #rrggbb colour by `factor`, clamped to sane display range."""
    factor = max(0.25, min(1.35, factor))
    raw = hex_colour.lstrip("#")
    channels = [int(raw[i:i + 2], 16) for i in (0, 2, 4)]
    scaled = [max(0, min(255, int(c * factor))) for c in channels]
    return "#{:02x}{:02x}{:02x}".format(*scaled)


# -------------------------------------------------------------------- mesh ---

class Mesh:
    """Vertices plus flat-shaded faces. Faces are index tuples, wound CCW."""

    def __init__(self) -> None:
        self.verts: list[Vec3] = []
        self.faces: list[tuple[tuple[int, ...], str]] = []
        # Drawn after `faces` so small parts (FAKRA, LEDs) are not buried by
        # the painter's sort when they sit flush against the enclosure.
        self.overlay_faces: list[tuple[tuple[int, ...], str]] = []
        # Optional top-face image: {"path": str, "corners": (4 Vec3, CCW from +Z),
        # "uvs": ((u,v)x4)}. Drawn after the solid mesh when the face is visible.
        self.decal: dict | None = None

    def add_box(self, centre: Vec3, size: Vec3, colour: str,
                top_colour: str | None = None, *,
                overlay: bool = False) -> None:
        cx, cy, cz = centre
        hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
        base = len(self.verts)
        for sx, sy, sz in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                           (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)):
            self.verts.append((cx + sx * hx, cy + sy * hy, cz + sz * hz))
        top = top_colour or colour
        target = self.overlay_faces if overlay else self.faces
        target.extend([
            ((base + 4, base + 5, base + 6, base + 7), top),      # +Z top
            ((base + 1, base + 0, base + 3, base + 2), colour),   # -Z bottom
            ((base + 0, base + 1, base + 5, base + 4), colour),   # -Y
            ((base + 2, base + 3, base + 7, base + 6), colour),   # +Y
            ((base + 1, base + 2, base + 6, base + 5), colour),   # +X front
            ((base + 3, base + 0, base + 4, base + 7), colour),   # -X back
        ])


# Palette matched to the FBX name-hint colours in gl_render (light/dark
# plastics, FAKRA, LEDs) so the software mesh reads like the GPU models.
BODY = "#2c2e32"
BODY_TOP = "#3a3d42"
BODY_AIR = "#2a2c30"
BODY_AIR_TOP = "#3c4046"
CONNECTOR = "#5c6068"
METAL = "#9ea3aa"
GOLD = "#d9b34a"
FAKRA_BLUE = "#406fbf"
FAKRA_RED = "#e22b2b"
LED_GREEN = "#34e659"
LED_BLUE = "#4099f5"
IMU_ICON = "#669ecc"
CHARGER = "#a8abaf"
BUMP = "#1a1b1d"


def air_mesh() -> Mesh:
    """Low-poly ReXgen AIR in the sensor/case frame, from Air_low.fbx.

    Authored to match the GPU path after MODEL_ROTATION["air"] (180 deg about
    Z), so both renderers agree: long axis on X (2.37), width on Y (1.54),
    height 0.71, vehicle connector at +X and the FAKRA pair at -X. The FBX has
    no whip antennas -- the red FAKRA is the GNSS antenna connector, blue
    beside it. Red sits on -Y, blue on +Y.
    """
    mesh = Mesh()
    # Main enclosure (FBX Encloser ~2.37 x 1.54 x 0.71 in the case frame).
    # Half-extents: X 1.185 (ends -1.145..+1.225), Y 0.77, Z 0.355.
    mesh.add_box((-0.04, 0.0, 0.0), (2.37, 1.54, 0.71), BODY_AIR, BODY_AIR_TOP)
    # FAKRA pair on the -X end -- identical housings, blue and red.
    # overlay=True: drawn after the body so the end face cannot bury them
    # (that looked like hollow / back-face-culled cubes). Far-side overlays
    # are still skipped in the renderer so they do not show through.
    mesh.add_box((-1.355, 0.36, 0.0), (0.26, 0.22, 0.22), FAKRA_BLUE,
                 overlay=True)
    mesh.add_box((-1.355, -0.36, 0.0), (0.26, 0.22, 0.22), FAKRA_RED,
                 overlay=True)
    # USB / vehicle-connector flush on the +X face (body ends at x=+1.145).
    mesh.add_box((1.235, 0.0, -0.08), (0.22, 0.55, 0.28), CONNECTOR)
    # REXGEN Air wordmark on the top face (Tk software renderer only).
    # Reads across the body: U runs along body -Y, V along +X.
    # Corners CCW from +Z for back-face culling.
    hx, hy, z = 0.14, 0.55, 0.358
    mesh.decal = {
        "path": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "assets", "rexgen_air_top.png"),
        "corners": (
            (-hx, hy, z),
            (-hx, -hy, z),
            (hx, -hy, z),
            (hx, hy, z),
        ),
        "uvs": ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    }
    return mesh


def rexgen2_mesh() -> Mesh:
    """Low-poly ReXgen 2 / IMU, proportioned from Rexgen2_IMU.fbx.

    Long axis on +X (2.6), width 1.52, height 0.56 -- thinner than the AIR.
    Charger-plastic block on +X, metal/gold on -X.
    """
    mesh = Mesh()
    # Black-plastic enclosure (FBX Black Plastic ~2.05 x 1.52 x 0.56).
    # Centre (-0.14,0,-0.02); half X 1.025 -> ends -1.165..+0.885; Y ±0.76; Z -0.30..+0.26
    mesh.add_box((-0.14, 0.0, -0.02), (2.05, 1.52, 0.56), BODY, BODY_TOP)
    # Charger flush on +X end (body +X at +0.885; half-depth 0.20).
    mesh.add_box((1.065, -0.02, 0.02), (0.40, 0.52, 0.37), CHARGER)
    # Metal / gold flush on -X end (body -X at -1.165).
    mesh.add_box((-1.215, -0.19, -0.02), (0.14, 0.37, 0.14), METAL)
    mesh.add_box((-1.275, 0.27, 0.01), (0.18, 0.20, 0.18), GOLD)
    # REXGEN 2 wordmark on the top face (Tk software renderer only).
    # Rotated 90 deg so the logo runs along +Y; U flipped to un-mirror.
    cx, hx, hy, z = -0.14, 0.14, 0.55, 0.262
    mesh.decal = {
        "path": os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "assets", "rexgen_2_top.png"),
        "corners": (
            (cx - hx, -hy, z),
            (cx + hx, -hy, z),
            (cx + hx, hy, z),
            (cx - hx, hy, z),
        ),
        "uvs": ((1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)),
    }
    return mesh


def device_mesh(model_key: str) -> Mesh:
    """Procedural enclosure for `model_key` (`air` / `rexgen2`)."""
    if (model_key or "").lower() == "air":
        return air_mesh()
    return rexgen2_mesh()


def rexgen_mesh(has_modem: bool) -> Mesh:
    """Back-compat wrapper: modem => AIR, otherwise ReXgen 2."""
    return air_mesh() if has_modem else rexgen2_mesh()


# ---------------------------------------------------------------- renderer ---

class Renderer:
    """Projects and draws a Mesh onto a Tkinter-like canvas."""

    # Default camera: classic 3/4 view from slightly above. Steeper elevation
    # (near -90) turns azimuth into a screen-roll and the grid looks tipped.
    HOME_AZIMUTH = 23.8
    HOME_ELEVATION = -161.4

    # Elevation is kept off the poles: at exactly 0 or 180 the up-vector is
    # degenerate and the view flips through itself as you drag past it.
    ELEVATION_LIMITS = (-179.0, -1.0)
    ZOOM_LIMITS = (0.2, 8.0)

    def __init__(self, canvas, scale: float = 62.0, distance: float = 9.0):
        self.canvas = canvas
        self.scale = scale
        self.distance = distance
        self.light = normalise((-0.35, -0.55, 0.75))
        self.azimuth = self.HOME_AZIMUTH
        self.elevation = self.HOME_ELEVATION
        self.zoom = 1.0
        self._decal_src = None          # Pillow image, loaded once per path
        self._decal_src_path = None
        self._decal_photo = None        # PhotoImage ref (Tk GC)
        self._decal_cache_key = None
        self._update_view()

    # -- camera ----------------------------------------------------------

    def _update_view(self) -> None:
        # Match gl_render._render_scene: shared elevation numbers are applied as
        # elevation+90. Without that offset, swapping renderers kept the same
        # azimuth/elevation/zoom values but jumped the view by 90 deg.
        self.view = mat_mul(rot_x(self.elevation + 90.0), rot_z(self.azimuth))

    def orbit(self, d_azimuth: float, d_elevation: float) -> None:
        """Rotate the camera about the object centre.

        The mesh is modelled around the origin and projection is centred on the
        canvas, so orbiting the view matrix pivots about the object -- no
        separate pivot point to track.
        """
        low, high = self.ELEVATION_LIMITS
        self.azimuth = (self.azimuth + d_azimuth) % 360.0
        self.elevation = max(low, min(high, self.elevation + d_elevation))
        self._update_view()

    def zoom_by(self, factor: float) -> None:
        low, high = self.ZOOM_LIMITS
        self.zoom = max(low, min(high, self.zoom * factor))

    def reset_view(self) -> None:
        self.azimuth = self.HOME_AZIMUTH
        self.elevation = self.HOME_ELEVATION
        self.zoom = 1.0
        self._update_view()

    # -- projection ------------------------------------------------------

    def project(self, v: Vec3, width: int, height: int) -> tuple[float, float, float]:
        """Perspective-project a view-space point. Returns (x, y, depth).

        DEPTH CONVENTION: +Z in view space points TOWARDS the viewer, so the
        camera distance is `distance - v[2]`. Getting this backwards (v[2] +
        distance) silently inverts back-face culling -- the renderer keeps the
        three far faces and discards the three near ones, so you see the inside
        of the box. The silhouette still looks vaguely box-shaped, which is why
        it reads as "wonky" rather than obviously broken.
        """
        z = self.distance - v[2]
        if z < 0.1:
            z = 0.1
        factor = self.scale * self.zoom * self.distance / z
        return (width / 2 + v[0] * factor,
                height / 2 - v[1] * factor,
                z)

    # -- drawing ---------------------------------------------------------

    # Shared with gl_render so "red = X = roll" holds in both renderers.
    AXIS_X = "#ff5d5d"
    AXIS_Y = "#5dff8f"
    AXIS_Z = "#6db4ff"

    def draw(self, mesh: Mesh, attitude: Mat3, width: int, height: int,
             show_axes: bool = True, gravity: Vec3 | None = None,
             show_grid: bool = True, show_ublox_axes: bool = False,
             axis_basis: Mat3 | None = None,
             world_triad_basis: Mat3 | None = None,
             axis_forward_face: str | None = None,
             show_arcs: bool = False,
             attitude_angles: tuple | None = None,
             show_nav_cube: bool = True) -> None:
        """Render one frame. Caller is responsible for clearing the canvas."""
        # World-space overlays (grid / arcs / triad) use self.view WITHOUT the
        # device attitude -- same order as gl_render._render_scene.
        if show_grid:
            self._draw_grid(width, height)
        if show_arcs and attitude_angles is not None:
            self._draw_rotation_arcs(attitude_angles, width, height)
        if show_axes:
            self._draw_world_triad(width, height, world_triad_basis)

        matrix = mat_mul(self.view, attitude)
        world = [transform(matrix, v) for v in mesh.verts]
        screen = [self.project(v, width, height) for v in world]

        # Body first, then overlays. Overlays that sit flush on the enclosure
        # share nearly the same painter depth as the body face; sorting them
        # together lets the body win and the part looks hollow / culled.
        # Far-side overlays (deeper than the body centre) are skipped so they
        # do not punch through when viewing from the opposite end.
        origin_depth = self.project(transform(matrix, (0.0, 0.0, 0.0)),
                                    width, height)[2]
        overlays = getattr(mesh, "overlay_faces", None) or ()
        for group, is_overlay in ((mesh.faces, False), (overlays, True)):
            order = []
            for indices, colour in group:
                depth = sum(screen[i][2] for i in indices) / len(indices)
                if is_overlay and depth > origin_depth + 0.08:
                    continue
                order.append((depth, indices, colour))
            order.sort(key=lambda item: -item[0])

            for _, indices, colour in order:
                pts = [world[i] for i in indices]
                normal = normalise(cross(sub(pts[1], pts[0]),
                                         sub(pts[2], pts[0])))
                if normal == (0.0, 0.0, 0.0):
                    continue
                # Back-face cull: the view vector points down -Z in view space.
                if normal[2] <= 0.02:
                    continue
                lit = 0.55 + 0.45 * max(0.0, dot(normal, self.light))
                flat = []
                for i in indices:
                    flat.extend(screen[i][:2])
                self.canvas.create_polygon(
                    *flat, fill=shade(colour, lit),
                    outline=shade(colour, 0.45), width=1)

        if getattr(mesh, "decal", None):
            self._draw_decal(mesh.decal, matrix, width, height)

        if show_axes:
            self._draw_axes(matrix, width, height, axis_basis,
                            axis_forward_face)
            if show_ublox_axes:
                self._draw_ublox_axes(matrix, width, height)
        if gravity is not None:
            self._draw_gravity(gravity, matrix, width, height)
        if show_nav_cube:
            self._draw_nav_cube(width, height, attitude)

    def _draw_decal(self, decal: dict, matrix: Mat3,
                    width: int, height: int) -> None:
        """Perspective-project a top-face PNG onto the canvas.

        Needs Pillow for the warp. Without it the decal is skipped -- the solid
        mesh still draws. The PhotoImage is kept on self so Tk does not GC it.
        """
        corners = decal.get("corners") or ()
        if len(corners) != 4:
            return
        world = [transform(matrix, c) for c in corners]
        normal = normalise(cross(sub(world[1], world[0]),
                                 sub(world[2], world[0])))
        if normal == (0.0, 0.0, 0.0) or normal[2] <= 0.02:
            return
        screen = [self.project(v, width, height) for v in world]
        # Quantise to keep the warp cache from churning every sub-pixel.
        # Include uvs so a mesh swap / orientation fix invalidates the cache.
        uvs = tuple(decal.get("uvs") or ())
        key = (decal.get("path"), uvs,
               tuple((round(p[0]), round(p[1])) for p in screen))
        if key != self._decal_cache_key or self._decal_photo is None:
            photo = self._warp_decal(decal, screen)
            if photo is None:
                return
            self._decal_photo = photo
            self._decal_cache_key = key
        xs = [p[0] for p in screen]
        ys = [p[1] for p in screen]
        self.canvas.create_image(min(xs), min(ys), anchor="nw",
                                 image=self._decal_photo)

    def _warp_decal(self, decal: dict, screen):
        """Warp the source PNG onto the projected quad; return a PhotoImage."""
        path = decal.get("path")
        if not path or not os.path.isfile(path):
            return None
        try:
            from PIL import Image, ImageTk
        except ImportError:
            return None
        try:
            if self._decal_src is None or self._decal_src_path != path:
                self._decal_src = Image.open(path).convert("RGBA")
                self._decal_src_path = path
            src = self._decal_src
        except OSError:
            return None

        xs = [p[0] for p in screen]
        ys = [p[1] for p in screen]
        left, top = min(xs), min(ys)
        right, bottom = max(xs), max(ys)
        out_w = max(1, int(math.ceil(right - left)))
        out_h = max(1, int(math.ceil(bottom - top)))
        # Skip tiny / edge-on projections.
        if out_w < 4 or out_h < 4 or out_w * out_h > 2_000_000:
            return None

        dst = [(p[0] - left, p[1] - top) for p in screen]
        sw, sh = src.size
        uvs = decal.get("uvs") or (
            (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        src_pts = [(u * sw, v * sh) for u, v in uvs]
        try:
            coeffs = _perspective_coeffs(dst, src_pts)
            try:
                resample = Image.Resampling.BILINEAR
            except AttributeError:
                resample = Image.BILINEAR
            warped = src.transform((out_w, out_h), Image.PERSPECTIVE, coeffs,
                                   resample)
        except Exception:                                 # noqa: BLE001
            return None
        return ImageTk.PhotoImage(warped)

    # Reference plane through the model origin (Z=0). The gimbal and mesh
    # centre sit on this plane; tilting swings half the body below it -- that
    # is the attitude readout, not a table the device rests on.
    GRID_HALF = 6
    GRID_STEP = 0.5
    GRID_Z = 0.0

    def _draw_grid(self, width: int, height: int) -> None:
        """Level world-space floor, drawn in fixed space (no device attitude).

        Lines fade with depth so the far edge recedes instead of reading as a
        flat wall of equal-weight strokes.
        """
        extent = self.GRID_HALF * self.GRID_STEP
        segments: list[tuple[Vec3, Vec3, bool]] = []
        for i in range(-self.GRID_HALF, self.GRID_HALF + 1):
            t = i * self.GRID_STEP
            centre = (i == 0)
            segments.append(((-extent, t, self.GRID_Z),
                             (extent, t, self.GRID_Z), centre))
            segments.append(((t, -extent, self.GRID_Z),
                             (t, extent, self.GRID_Z), centre))

        # Depth range across the whole grid, used to normalise the fade.
        projected = []
        for start, end, centre in segments:
            a = self.project(transform(self.view, start), width, height)
            b = self.project(transform(self.view, end), width, height)
            projected.append((a, b, centre, (a[2] + b[2]) / 2))

        depths = [item[3] for item in projected]
        near, far = min(depths), max(depths)
        span = (far - near) or 1.0

        for a, b, centre, depth in projected:
            # 1.0 at the near edge, 0.0 at the far edge.
            nearness = 1.0 - (depth - near) / span
            level = 0.28 + 0.5 * nearness
            colour = shade("#5b6878" if centre else "#39424f", level)
            self.canvas.create_line(a[0], a[1], b[0], b[1],
                                    fill=colour, width=2 if centre else 1)

    def _line3(self, a: Vec3, b: Vec3, width: int, height: int,
               colour: str, line_width: int = 2, dash=None,
               arrow: str | None = None) -> tuple:
        """Project and stroke a world-space segment. Returns screen endpoints."""
        pa = self.project(transform(self.view, a), width, height)
        pb = self.project(transform(self.view, b), width, height)
        kwargs = {"fill": colour, "width": line_width}
        if dash is not None:
            kwargs["dash"] = dash
        if arrow is not None:
            kwargs["arrow"] = arrow
            kwargs["arrowshape"] = (9, 11, 3)
        self.canvas.create_line(pa[0], pa[1], pb[0], pb[1], **kwargs)
        return pa, pb

    def _nearest_grid_corner(self) -> Vec3:
        """Grid corner nearest the camera -- same idea as gl_render."""
        extent = self.GRID_HALF * self.GRID_STEP
        z = self.GRID_Z
        best, best_depth = (extent, extent, z), None
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                corner = (sx * extent, sy * extent, z)
                depth = self.project(transform(self.view, corner), 100, 100)[2]
                # project() depth is distance from camera; smaller = nearer.
                if best_depth is None or depth < best_depth:
                    best_depth, best = depth, corner
        return best

    def _draw_world_triad(self, width: int, height: int,
                          triad_basis: Mat3 | None = None) -> None:
        """FWD/LEFT/UP reference at the nearest grid corner.

        Rotated by triad_basis (face remap + chip rotation + manual level
        offset -- same as the body arrows) so corner FWD matches configured
        device +X after auto-level. Stays fixed against live attitude; falls
        back to grid axes with no mapping. The nav cube is separate and
        unaffected.
        """
        origin = self._nearest_grid_corner()
        length = 0.55
        axes = [
            ((length, 0.0, 0.0), self.AXIS_X, "FWD"),
            ((0.0, length, 0.0), self.AXIS_Y, "LEFT"),
            ((0.0, 0.0, length), self.AXIS_Z, "UP"),
        ]
        if triad_basis is not None:
            axes = [(transform(triad_basis, v), colour, label)
                    for v, colour, label in axes]
        for vec, colour, label in axes:
            tip = (origin[0] + vec[0], origin[1] + vec[1], origin[2] + vec[2])
            _a, b = self._line3(origin, tip, width, height, colour,
                                line_width=2, arrow="last")
            label_pos = (
                origin[0] + vec[0] * 1.35,
                origin[1] + vec[1] * 1.35,
                origin[2] + vec[2] * 1.35,
            )
            p = self.project(transform(self.view, label_pos), width, height)
            self.canvas.create_text(p[0], p[1], text=label, fill=colour,
                                    font=("Consolas", 9, "bold"))

    # Enclosure faces in the sensor/body frame, matching imu_rxc.FACE_VECTORS
    # and the GL nav cube (FRONT=+X, BACK=-X, LEFT=+Y, RIGHT=-Y, TOP=+Z,
    # BOTTOM=-Z). Label colour matches the axis that face sits on.
    def _nav_faces(self):
        return (
            ("FRONT",  (1.0, 0.0, 0.0), self.AXIS_X,
             [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
            ("BACK",   (-1.0, 0.0, 0.0), self.AXIS_X,
             [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)]),
            ("LEFT",   (0.0, 1.0, 0.0), self.AXIS_Y,
             [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)]),
            ("RIGHT",  (0.0, -1.0, 0.0), self.AXIS_Y,
             [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
            ("TOP",    (0.0, 0.0, 1.0), self.AXIS_Z,
             [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
            ("BOTTOM", (0.0, 0.0, -1.0), self.AXIS_Z,
             [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        )

    def _draw_nav_cube(self, width: int, height: int,
                       attitude: Mat3) -> None:
        """Labelled orientation cube in the top-right corner.

        Tilts with the device so FRONT/TOP/… stay glued to the same enclosure
        faces as the mesh — useful for seeing which case face points skyward.
        """
        matrix = mat_mul(self.view, attitude)
        cx, cy = width - 64, 64
        s, h = 24.0, 0.95

        def to_screen(v: Vec3) -> tuple[float, float]:
            w = transform(matrix, (v[0] * h, v[1] * h, v[2] * h))
            return (cx + w[0] * s, cy - w[1] * s)

        visible = []
        for name, normal, colour, quad in self._nav_faces():
            wn = transform(matrix, normal)
            if wn[2] <= 0.02:                 # back-facing; hidden on a solid cube
                continue
            visible.append((name, colour, quad, wn[2]))

        # Faces first (opaque), then labels so text is never overdrawn.
        for _name, _colour, quad, facing in visible:
            pts = [to_screen(v) for v in quad]
            flat = [c for p in pts for c in p]
            grey = int(min(1.0, 0.15 + 0.16 * facing) * 255)
            fill = f"#{grey:02x}{grey:02x}{min(255, grey + 8):02x}"
            self.canvas.create_polygon(*flat, fill=fill, outline="#6f747c",
                                       width=1)
        for name, colour, _quad, _facing in visible:
            normal = next(n for nm, n, _c, _q in self._nav_faces() if nm == name)
            lp = to_screen(tuple(c * 1.05 for c in normal))
            self.canvas.create_text(lp[0], lp[1], text=name, fill=colour,
                                    font=("Consolas", 8, "bold"))

    def _draw_rotation_arcs(self, angles: tuple, width: int,
                            height: int) -> None:
        """Pitch/roll/yaw swept arcs in the level frame -- mirrors gl_render.

        Roll about X (red), pitch about Y (green), yaw about Z (blue).
        Pitch uses the same (u,v)=(+X,+Z) basis as OpenGL so nose-up sweeps
        the same way the mesh tips.
        """
        roll, pitch, yaw = angles
        radius = 1.55
        specs = (
            (roll, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), self.AXIS_X, "ROLL"),
            (pitch, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.AXIS_Y, "PITCH"),
            (yaw, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), self.AXIS_Z, "YAW"),
        )
        for angle, u, v, colour, name in specs:
            if angle is None:
                continue
            # Faint reference ring.
            ring = []
            for step in range(72):
                t = math.radians(step * 5.0)
                c, s = math.cos(t) * radius, math.sin(t) * radius
                pt = (u[0] * c + v[0] * s, u[1] * c + v[1] * s,
                      u[2] * c + v[2] * s)
                sp = self.project(transform(self.view, pt), width, height)
                ring.extend(sp[:2])
            ring.extend(ring[:2])  # close the loop
            dim = shade(colour, 0.35)
            self.canvas.create_line(*ring, fill=dim, width=1)

            # Bright swept arc 0 -> angle.
            steps = max(2, int(abs(angle) / 2.0) + 2)
            arc = []
            for i in range(steps + 1):
                t = math.radians(angle * i / steps)
                c, s = math.cos(t) * radius, math.sin(t) * radius
                pt = (u[0] * c + v[0] * s, u[1] * c + v[1] * s,
                      u[2] * c + v[2] * s)
                sp = self.project(transform(self.view, pt), width, height)
                arc.extend(sp[:2])
            if len(arc) >= 4:
                self.canvas.create_line(*arc, fill=colour, width=3)

            t = math.radians(angle)
            c, s = math.cos(t) * radius, math.sin(t) * radius
            point = (u[0] * c + v[0] * s, u[1] * c + v[1] * s,
                     u[2] * c + v[2] * s)
            self._line3((0.0, 0.0, 0.0), point, width, height, colour,
                        line_width=1)
            marker = self.project(transform(self.view, point), width, height)
            r = 3
            self.canvas.create_oval(marker[0] - r, marker[1] - r,
                                    marker[0] + r, marker[1] + r,
                                    fill=colour, outline=colour)

            normal = cross(u, v)
            offset = (point[0] * 1.16 + normal[0] * 0.22,
                      point[1] * 1.16 + normal[1] * 0.22,
                      point[2] * 1.16 + normal[2] * 0.22)
            shown = round(angle)
            if shown == 0:
                shown = 0.0
            lp = self.project(transform(self.view, offset), width, height)
            self.canvas.create_text(
                lp[0], lp[1], text=f"{name} {shown:+.0f}", fill=colour,
                font=("Consolas", 9, "bold"))

    def _draw_axes(self, matrix: Mat3, width: int, height: int,
                   axis_basis: Mat3 | None = None,
                   axis_forward_face: str | None = None) -> None:
        """IMU-frame axes in body space (remapped when axis_basis is set)."""
        basis = axis_basis or IDENTITY
        origin = self.project(transform(matrix, (0, 0, 0)), width, height)
        x_label = "+X"
        if axis_basis is not None and axis_forward_face is not None:
            # See gl_render: name the exit face so "FWD (LEFT)" is not misread
            # as the LEFT world direction.
            x_label = f"+X = FWD (out {axis_forward_face} face)"
        axes = (
            ((2.0, 0, 0), self.AXIS_X, x_label),
            ((0, 1.6, 0), self.AXIS_Y, "+Y"),
            ((0, 0, 1.4), self.AXIS_Z, "+Z"),
        )
        for vec, colour, label in axes:
            body = transform(basis, vec)
            end = self.project(transform(matrix, body), width, height)
            self.canvas.create_line(origin[0], origin[1], end[0], end[1],
                                    fill=colour, width=3, arrow="last",
                                    arrowshape=(11, 13, 4))
            self.canvas.create_text(end[0], end[1] - 11, text=label,
                                    fill=colour,
                                    font=("Consolas", 11, "bold"))

    def _draw_ublox_axes(self, matrix: Mat3, width: int, height: int) -> None:
        """AIR only: dotted Ublox triad (ICM +X, flipped +Y/+Z)."""
        origin = self.project(transform(matrix, (0, 0, 0)), width, height)
        scale = 1.85
        axes = (
            ((scale, 0.0, 0.0), self.AXIS_X, "u+X"),
            ((0.0, -scale, 0.0), self.AXIS_Y, "u+Y"),
            ((0.0, 0.0, -scale), self.AXIS_Z, "u+Z"),
        )
        for vec, colour, label in axes:
            end = self.project(transform(matrix, vec), width, height)
            self.canvas.create_line(origin[0], origin[1], end[0], end[1],
                                    fill=colour, width=2, dash=(4, 4),
                                    arrow="last", arrowshape=(9, 11, 3))
            self.canvas.create_text(end[0], end[1] + 12, text=label,
                                    fill=colour, font=("Consolas", 10))

    def _draw_gravity(self, accel: Vec3, matrix: Mat3, width: int,
                      height: int) -> None:
        """Gravity direction -- "which way is down", pointing at the floor.

        Two things are needed to make this correct:

        1. NEGATE the accelerometer vector. At rest an accelerometer reads +1 g
           along the axis pointing UP (specific force opposing gravity), so the
           raw vector points skyward. Drawing that and labelling it "g" is
           backwards.
        2. Rotate it by the DEVICE ATTITUDE, not just the camera. The reading
           is in device coordinates; plotting those components directly in
           world axes only looks right while the device is near level, and
           swings wrongly once it is properly tilted.

        With both applied this pins to true world-down at every attitude -- and
        because the attitude is itself derived from this vector, any visible
        deviation from vertical means real linear acceleration is being
        measured, not just tilt. That makes the arrow a live sanity check
        rather than decoration.
        """
        direction = normalise(accel)
        if direction == (0.0, 0.0, 0.0):
            return
        # Negate: gravity opposes the measured specific force.
        direction = (-direction[0], -direction[1], -direction[2])
        tail = transform(matrix, (0.0, 0.0, 0.0))
        head = transform(matrix, tuple(c * 1.5 for c in direction))
        a = self.project(tail, width, height)
        b = self.project(head, width, height)
        self.canvas.create_line(a[0], a[1], b[0], b[1], fill="#f5d76e",
                                width=2, dash=(5, 3), arrow="last")
        self.canvas.create_text(b[0] + 14, b[1], text="g", fill="#f5d76e",
                                font=("Consolas", 10, "bold"))
