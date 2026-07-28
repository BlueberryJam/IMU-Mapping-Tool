"""
gl_render.py - GPU renderer: an OpenGL widget that drops into the Tk window.

Replaces the pure-Python mesh3d rasteriser when PyOpenGL is available. Measured
on an Intel Iris Xe: 77,000 triangles at 65 fps via a GPU buffer, against 5,288
triangles at 24 fps for the software path -- roughly 40x the throughput.

ANTI-ALIASING
    pyopengltk builds its context with the legacy ChoosePixelFormat, which has
    no multisample path (MSAA needs wglChoosePixelFormatARB), and asks for only
    a 16-bit depth buffer. Rather than fight that, everything is drawn into an
    offscreen framebuffer at SUPERSAMPLE x resolution with a 24-bit depth
    attachment, then blitted down with linear filtering. That gives AA on any
    driver and fixes the depth precision at the same time.

FIXED-FUNCTION GL
    pyopengltk hands back a compatibility context, so this uses the fixed
    pipeline (glLoadMatrixf, GL_LIGHTING) instead of shaders. Less code, no
    GLSL version negotiation, and ample for one lit mesh.
"""

from __future__ import annotations

import collections
import math
import os

import numpy as np
from OpenGL.GL import *

import mesh3d  # noqa: F403
from OpenGL.GL import shaders  # noqa: F401  (kept for future shader path)
from pyopengltk import OpenGLFrame

SUPERSAMPLE = 2          # 2 => 4x the pixels; 1 disables AA
MODEL_FIT = 2.6          # longest model axis is scaled to this, matching
                         # the primitive mesh so camera defaults carry over

BG = (0.078, 0.090, 0.110, 1.0)
GRID_COLOUR = (0.223, 0.259, 0.310)
GRID_CENTRE = (0.357, 0.408, 0.471)

# The real enclosures are light grey, so that is the default for anything
# without a usable colour.
DEFAULT_BODY = (0.72, 0.73, 0.75)

# Below this luminance a surface renders as a black blob whatever the lighting
# does, so such values are lifted rather than used directly.
MIN_LUMINANCE = 0.06

# FBX DiffuseColor is NOT a reliable display colour for these exports. Blender's
# Principled BSDF base colour does not map to it, so materials come through at
# implausible values -- "Plastic White 15" exports at 0.080, and "Black Plastic"
# and "Plastic bump" at 0.007 and 0.000. Rendering those verbatim turned the
# whole ReXgen 2 enclosure into a black slab. Material NAMES survive the export
# intact and are far more informative, so they are consulted first.
NAME_HINTS = {
    # lights
    "led green": (0.20, 0.90, 0.35),
    "led blue": (0.25, 0.60, 0.98),
    "automotive led": (0.20, 0.90, 0.35),
    # metals
    "gold": (0.85, 0.70, 0.30),
    "metal": (0.62, 0.65, 0.70),
    "screw": (0.55, 0.57, 0.61),
    "usb": (0.58, 0.60, 0.64),
    # plastics
    "plastic white": (0.86, 0.87, 0.88),
    "black plastic": (0.17, 0.18, 0.20),
    "plastic bump": (0.22, 0.23, 0.25),
    "charger plastic": (0.66, 0.67, 0.70),
    "sim cover": (0.20, 0.21, 0.23),
    "sim card": (0.82, 0.74, 0.38),
    # connectors / markings
    "imu icon": (0.40, 0.62, 0.85),
    "fraka blue": (0.25, 0.45, 0.80),
    "fakra blue": (0.25, 0.45, 0.80),
    "farka red": (0.78, 0.20, 0.20),
    "fakra red": (0.78, 0.20, 0.20),
    "orange": (0.88, 0.40, 0.08),
    "vheacal conecter": (0.28, 0.29, 0.31),
    "encloser": DEFAULT_BODY,
    "enclosure": DEFAULT_BODY,
}


def _rotation_matrix(degrees):
    """XYZ-Euler rotation matrix, or None when there is nothing to do."""
    if not degrees or all(abs(a) < 1e-9 for a in degrees):
        return None
    rx, ry, rz = (math.radians(a) for a in degrees)
    cos, sin = math.cos, math.sin
    mx = np.array([[1, 0, 0], [0, cos(rx), -sin(rx)], [0, sin(rx), cos(rx)]])
    my = np.array([[cos(ry), 0, sin(ry)], [0, 1, 0], [-sin(ry), 0, cos(ry)]])
    mz = np.array([[cos(rz), -sin(rz), 0], [sin(rz), cos(rz), 0], [0, 0, 1]])
    return (mz @ my @ mx).astype(np.float32)


def _luminance(colour) -> float:
    return 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]


def _material_colour(material: dict) -> tuple[float, float, float]:
    name = (material.get("name") or "").lower().strip()
    for key, colour in NAME_HINTS.items():
        if key in name:
            return colour

    colour = material.get("colour") or DEFAULT_BODY
    # 0.8 flat grey is the FBX default -- "no diffuse authored".
    if all(abs(c - 0.8) < 1e-3 for c in colour):
        return DEFAULT_BODY
    # Too dark to see. Preserve the hue, lift it to something renderable.
    lum = _luminance(colour)
    if lum < MIN_LUMINANCE:
        if lum < 1e-4:
            return (0.20, 0.21, 0.23)
        scale = MIN_LUMINANCE * 3.0 / lum
        return tuple(min(1.0, c * scale) for c in colour)
    return colour


class GLView(OpenGLFrame):
    """OpenGL replacement for the Tk canvas view.

    Exposes the same camera API as mesh3d.Renderer so the viewer can switch
    between the two without special-casing.
    """

    # Match mesh3d. Captured from a live orbit the user liked.
    HOME_AZIMUTH = 23.8
    HOME_ELEVATION = -161.4
    ELEVATION_LIMITS = (-179.0, -1.0)
    ZOOM_LIMITS = (0.2, 8.0)

    GRID_HALF = 6
    GRID_STEP = 0.5

    def __init__(self, master, mesh, model_path=None, model_rotation=(0, 0, 0),
                 **kwargs):
        super().__init__(master, **kwargs)
        self.mesh = mesh
        self.model_path = model_path
        # Per-model correction, degrees about X, Y, Z, applied to the mesh at
        # load. Lets an export whose axes do not match the IMU frame be
        # corrected here instead of re-exporting from Blender each time.
        self.model_rotation = tuple(model_rotation)
        self.animate = 0                 # driven by the viewer's tick instead
        self.azimuth = self.HOME_AZIMUTH
        self.elevation = self.HOME_ELEVATION
        self.zoom = 1.0
        self.attitude = (0.0, 0.0)       # pitch, roll in degrees (readout / arcs)
        self.gravity = None
        # (roll, pitch, yaw) in degrees, straight from the device channels.
        self.attitude_angles = None
        # 3x3 row-major attitude for the mesh. Preferred over Euler: a full
        # pitch flip through +/-90 makes roll jump by ~180 deg and the model
        # appears to break. The accel-vector matrix has no such singularity.
        self.attitude_matrix = None
        # Optional IMU remapping basis for the coloured XYZ triad only.
        self.axis_basis = None
        # Corner FWD/LEFT/UP triad: same leveled basis as the body arrows
        # (face remap + manual offset) so both agree after auto-level.
        self.world_triad_basis = None
        # When a forward face is configured, tag the +X arrow so the axis that
        # moves with the remap is the one that reads "forward".
        self.axis_forward_face = None
        self.show_arcs = True
        self.show_grid = True
        self.show_axes = True
        # AIR only: dotted NEO-M8U triad in the ICM Accel body frame
        # (same +X, flipped +Y/+Z). Off by default; viewer toggles it.
        self.show_ublox_axes = False
        # Labelled orientation cube (FreeCAD-style), parked in a corner and
        # tilting with the device so the named faces are always readable.
        self.show_nav_cube = True
        self._ready = False
        self._fbo = None
        self._fbo_size = (0, 0)
        self._label_cache = collections.OrderedDict()
        self._prepare_geometry()

    def release_gl_resources(self) -> None:
        """Free FBO, mesh textures, and label-cache textures.

        Call while the widget (and its GL context) is still alive — typically
        just before destroying the view on a renderer / device swap. Skipping
        this leaks GPU memory across repeated rebuilds.
        """
        if not self._ready:
            return
        try:
            self.tkMakeCurrent()
        except Exception:                             # noqa: BLE001
            return
        try:
            if self._fbo is not None:
                try:
                    glDeleteFramebuffers(1, [self._fbo])
                    glDeleteTextures([self._colour_tex])
                    glDeleteRenderbuffers(1, [self._depth_rb])
                except Exception:                     # noqa: BLE001
                    pass
                self._fbo = None
            for entry in getattr(self, "_ranges", []):
                tex = entry.get("texture")
                if tex:
                    try:
                        glDeleteTextures([tex])
                    except Exception:                 # noqa: BLE001
                        pass
                    entry["texture"] = None
            while self._label_cache:
                _key, old = self._label_cache.popitem(last=False)
                if old:
                    try:
                        glDeleteTextures([old[0]])
                    except Exception:                 # noqa: BLE001
                        pass
        except Exception:                             # noqa: BLE001
            pass
        self._ready = False

    # ------------------------------------------------------------- geometry

    def _prepare_geometry(self) -> None:
        """Centre the model on its bounding box and scale to a known size.

        The FBX is in millimetres and not centred (X spans -59.8..52.8), so
        without this it would orbit about a point outside itself.
        """
        positions = self.mesh.positions.astype(np.float32)
        normals = self.mesh.normals.astype(np.float32)

        # Orientation correction first, so centring and scaling are measured on
        # the corrected mesh.
        rot = _rotation_matrix(self.model_rotation)
        if rot is not None:
            positions = (positions @ rot.T).astype(np.float32)
            normals = (normals @ rot.T).astype(np.float32)

        low, high = positions.min(axis=0), positions.max(axis=0)
        centre = (low + high) / 2.0
        extent = float((high - low).max()) or 1.0
        scale = MODEL_FIT / extent
        self._positions = ((positions - centre) * scale).astype(np.float32)
        self._normals = normals
        self.model_size = (high - low) * scale

        materials = self.mesh.materials or []
        per_tri = np.asarray(self.mesh.material_ids)

        # Triangles are SORTED BY MATERIAL so each material becomes one
        # contiguous range. Without that, binding a texture per material would
        # mean a draw call per triangle.
        order = np.argsort(per_tri, kind="stable")
        tri_vertex = (order[:, None] * 3 + np.arange(3)[None, :]).ravel()
        self._positions = self._positions[tri_vertex]
        self._normals = self._normals[tri_vertex]
        uvs = self.mesh.uvs
        self._uvs = (uvs[tri_vertex].astype(np.float32) if len(uvs) == len(tri_vertex)
                     else np.zeros((len(tri_vertex), 2), dtype=np.float32))
        sorted_mat = per_tri[order]

        # Contiguous [start, count) vertex ranges, one per material.
        self._ranges = []
        colours = np.zeros((len(self._positions), 3), dtype=np.float32)
        if len(sorted_mat):
            edges = np.flatnonzero(np.diff(sorted_mat)) + 1
            starts = np.concatenate([[0], edges])
            ends = np.concatenate([edges, [len(sorted_mat)]])
            for start, end in zip(starts, ends):
                mat_index = int(sorted_mat[start])
                material = (materials[mat_index]
                            if 0 <= mat_index < len(materials) else {})
                colour = _material_colour(material)
                colours[start * 3:end * 3] = colour
                self._ranges.append({
                    "first": int(start * 3),
                    "count": int((end - start) * 3),
                    "material": material,
                    "colour": colour,
                })
        self._colours = colours
        self._textures = {}          # id(material) -> GL texture name
        self.texture_report = []     # (material name, path, status)

    # --------------------------------------------------------------- camera

    def _update_view(self) -> None:
        pass        # matrices are rebuilt each frame; kept for API symmetry

    def orbit(self, d_azimuth: float, d_elevation: float) -> None:
        low, high = self.ELEVATION_LIMITS
        self.azimuth = (self.azimuth + d_azimuth) % 360.0
        self.elevation = max(low, min(high, self.elevation + d_elevation))

    def zoom_by(self, factor: float) -> None:
        low, high = self.ZOOM_LIMITS
        self.zoom = max(low, min(high, self.zoom * factor))

    def reset_view(self) -> None:
        self.azimuth = self.HOME_AZIMUTH
        self.elevation = self.HOME_ELEVATION
        self.zoom = 1.0

    def set_attitude(self, pitch: float, roll: float) -> None:
        self.attitude = (pitch, roll)

    def set_attitude_matrix(self, matrix) -> None:
        """Row-major 3x3 body->world attitude used to pose the mesh."""
        self.attitude_matrix = matrix

    def set_axis_basis(self, matrix) -> None:
        """Optional body-frame basis for the XYZ triad (IMU remapping preview).

        None keeps the triad aligned with the enclosure body axes. When set,
        only the coloured arrows move -- the mesh attitude is unchanged.
        """
        self.axis_basis = matrix

    def set_world_triad_basis(self, matrix) -> None:
        """Basis for the corner FWD/LEFT/UP reference.

        Same matrix as the body arrows (face remap + manual level offset) so
        the corner FWD matches configured +X after auto-level. None keeps it
        aligned to the fixed world axes.
        """
        self.world_triad_basis = matrix

    def set_axis_forward_face(self, face) -> None:
        """Enclosure face configured as forward (+X); None hides the FWD tag."""
        self.axis_forward_face = face

    def set_gravity(self, vector) -> None:
        self.gravity = vector

    def set_attitude_angles(self, roll, pitch, yaw) -> None:
        """Device-reported roll/pitch/yaw in degrees; None hides that arc."""
        self.attitude_angles = (roll, pitch, yaw)

    # ------------------------------------------------------------ GL set-up

    def initgl(self) -> None:
        if not self._ready:
            self._ready = True
            self._vertex_count = len(self._positions)
            glEnableClientState(GL_VERTEX_ARRAY)
            glEnableClientState(GL_NORMAL_ARRAY)
            glEnableClientState(GL_COLOR_ARRAY)
            glEnable(GL_DEPTH_TEST)
            glEnable(GL_LIGHTING)
            glEnable(GL_LIGHT0)
            glEnable(GL_COLOR_MATERIAL)
            glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
            glLightfv(GL_LIGHT0, GL_POSITION, [-0.4, -0.6, 1.0, 0.0])
            glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.95, 0.95, 0.95, 1.0])
            glLightfv(GL_LIGHT0, GL_AMBIENT, [0.35, 0.36, 0.40, 1.0])
            glShadeModel(GL_SMOOTH)
            self._load_textures()
        glViewport(0, 0, self.width, self.height)

    def _ensure_fbo(self, width: int, height: int) -> bool:
        """(Re)build the supersampled offscreen target. False if unsupported."""
        target = (width * SUPERSAMPLE, height * SUPERSAMPLE)
        if self._fbo is not None and self._fbo_size == target:
            return True
        if self._fbo is not None:
            glDeleteFramebuffers(1, [self._fbo])
            glDeleteTextures([self._colour_tex])
            glDeleteRenderbuffers(1, [self._depth_rb])
            self._fbo = None

        max_size = glGetIntegerv(GL_MAX_TEXTURE_SIZE)
        if target[0] > max_size or target[1] > max_size or min(target) <= 0:
            return False

        fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        colour = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, colour)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, target[0], target[1], 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, colour, 0)
        depth = glGenRenderbuffers(1)
        glBindRenderbuffer(GL_RENDERBUFFER, depth)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24,
                              target[0], target[1])
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                  GL_RENDERBUFFER, depth)
        ok = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        if not ok:
            return False
        self._fbo, self._colour_tex, self._depth_rb = fbo, colour, depth
        self._fbo_size = target
        return True

    # -------------------------------------------------------------- drawing

    def redraw(self) -> None:
        width = max(int(self.width), 1)
        height = max(int(self.height), 1)
        supersampled = SUPERSAMPLE > 1 and self._ensure_fbo(width, height)

        if supersampled:
            glBindFramebuffer(GL_FRAMEBUFFER, self._fbo)
            glViewport(0, 0, *self._fbo_size)
            self._render_scene(*self._fbo_size)
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glViewport(0, 0, width, height)
            self._blit_downsampled()
        else:
            glViewport(0, 0, width, height)
            self._render_scene(width, height)

        # Corner overlay, drawn straight to the default framebuffer (after the
        # AA blit) so it stays crisp and never fights the model for depth.
        if self.show_nav_cube:
            self._draw_nav_cube(width, height)

    # Enclosure faces in the sensor/body frame, matching imu_rxc.FACE_VECTORS
    # (FRONT=+X, BACK=-X, LEFT=+Y, RIGHT=-Y, TOP=+Z, BOTTOM=-Z). The label
    # colour matches the axis that face sits on, tying the cube to the triad.
    _NAV_H = 1.0
    NAV_FACES = (
        ("FRONT",  (1.0, 0.0, 0.0),
         [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
        ("BACK",   (-1.0, 0.0, 0.0),
         [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)]),
        ("LEFT",   (0.0, 1.0, 0.0),
         [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)]),
        ("RIGHT",  (0.0, -1.0, 0.0),
         [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)]),
        ("TOP",    (0.0, 0.0, 1.0),
         [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ("BOTTOM", (0.0, 0.0, -1.0),
         [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
    )

    def _draw_nav_cube(self, width: int, height: int) -> None:
        """A small labelled cube that mirrors the model's orientation so the
        six named enclosure faces stay glued to the same sides as the mesh."""
        size = max(78, min(120, int(min(width, height) * 0.17)))
        margin = 10
        glViewport(width - size - margin, height - size - margin, size, size)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        r = 2.25
        glOrtho(-r, r, -r, r, -10.0, 10.0)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        # Same camera orbit, then the device attitude -- a labelled twin of the
        # model's pose. Mirrors _render_scene's transform order exactly.
        glRotatef(self.elevation + 90.0, 1.0, 0.0, 0.0)
        glRotatef(self.azimuth, 0.0, 0.0, 1.0)
        if self.attitude_matrix is not None:
            self._mult_matrix(self.attitude_matrix)
        else:
            pitch, roll = self.attitude
            yaw = 0.0
            if self.attitude_angles and self.attitude_angles[2] is not None:
                yaw = self.attitude_angles[2]
            glRotatef(yaw, 0.0, 0.0, 1.0)
            glRotatef(-pitch, 0.0, 1.0, 0.0)
            glRotatef(roll, 1.0, 0.0, 0.0)

        # The enclosure mesh has MODEL_ROTATION baked into its vertices
        # (_prepare_geometry) -- the chip-mounting offset, -90 deg about Z on
        # the AIR. The cube is drawn from raw FACE_VECTORS, so without the same
        # rotation its faces sit 90 deg off from the mesh and the body arrows on
        # the AIR (the ReXgen 2 is identity, so it was never visible there).
        rot = _rotation_matrix(self.model_rotation)
        if rot is not None:
            self._mult_matrix(rot)

        glClear(GL_DEPTH_BUFFER_BIT)
        glEnable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)

        modelview = glGetFloatv(GL_MODELVIEW_MATRIX)

        def eye_z(n):
            # Normal's eye-space Z; > 0 means the face points at the camera.
            return (modelview[0][2] * n[0] + modelview[1][2] * n[1]
                    + modelview[2][2] * n[2])

        h = self._NAV_H
        axis_colour = {"FRONT": self.AXIS_X, "BACK": self.AXIS_X,
                       "LEFT": self.AXIS_Y, "RIGHT": self.AXIS_Y,
                       "TOP": self.AXIS_Z, "BOTTOM": self.AXIS_Z}

        # Filled faces, brighter when they face the camera.
        for _name, n, quad in self.NAV_FACES:
            v = 0.15 + 0.12 * max(0.0, eye_z(n))
            glColor3f(v, v, v * 1.06)
            glBegin(GL_QUADS)
            for cx, cy, cz in quad:
                glVertex3f(cx * h, cy * h, cz * h)
            glEnd()

        # Edges.
        glColor3f(0.44, 0.47, 0.52)
        glLineWidth(1.5)
        for _name, _n, quad in self.NAV_FACES:
            glBegin(GL_LINE_LOOP)
            for cx, cy, cz in quad:
                glVertex3f(cx * h, cy * h, cz * h)
            glEnd()
        glLineWidth(1.0)

        # Labels only on the camera-facing faces, so back labels never bleed
        # through. _draw_label billboards using this same modelview.
        for name, n, _quad in self.NAV_FACES:
            if eye_z(n) <= 0.10:
                continue
            centre = (n[0] * 1.04 * h, n[1] * 1.04 * h, n[2] * 1.04 * h)
            self._draw_label(name, centre, axis_colour[name], scale=0.5)

        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glViewport(0, 0, width, height)
        glEnable(GL_DEPTH_TEST)

    def _render_scene(self, width: int, height: int) -> None:
        glClearColor(*BG)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_DEPTH_TEST)

        aspect = width / max(height, 1)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        self._perspective(38.0, aspect, 0.1, 200.0)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        distance = 9.0 / max(self.zoom, 1e-3)
        glTranslatef(0.0, 0.0, -distance)
        glRotatef(self.elevation + 90.0, 1.0, 0.0, 0.0)
        glRotatef(self.azimuth, 0.0, 0.0, 1.0)

        if self.show_grid:
            self._draw_grid()
        if self.show_arcs:
            self._draw_rotation_arcs()
        if self.show_axes:
            self._draw_world_triad()

        glPushMatrix()
        # MESH ATTITUDE comes from a 3x3 matrix (accel-vector based), not from
        # Euler pitch/roll. A 360 deg pitch flip drives roll through +/-180 at
        # the vertical singularity and the model appears to snap/break; the
        # matrix path has no such discontinuity. Device Euler still drives the
        # arcs -- those show what the firmware reports, unchanged.
        if self.attitude_matrix is not None:
            self._mult_matrix(self.attitude_matrix)
        else:
            pitch, roll = self.attitude
            yaw = 0.0
            if self.attitude_angles:
                reported = self.attitude_angles[2]
                if reported is not None:
                    yaw = reported
            glRotatef(yaw, 0.0, 0.0, 1.0)
            glRotatef(-pitch, 0.0, 1.0, 0.0)
            glRotatef(roll, 1.0, 0.0, 0.0)
        self._draw_mesh()
        if self.show_axes:
            self._draw_axes()
            if self.show_ublox_axes:
                self._draw_ublox_axes()
        if self.gravity is not None:
            self._draw_gravity()
        glPopMatrix()

    @staticmethod
    def _mult_matrix(matrix) -> None:
        """Multiply the current GL matrix by a row-major 3x3 attitude."""
        # OpenGL wants column-major 4x4.
        m16 = (matrix[0][0], matrix[1][0], matrix[2][0], 0.0,
               matrix[0][1], matrix[1][1], matrix[2][1], 0.0,
               matrix[0][2], matrix[1][2], matrix[2][2], 0.0,
               0.0, 0.0, 0.0, 1.0)
        glMultMatrixf(m16)

    def _load_textures(self) -> None:
        """Upload each material's base-colour map. Missing files are recorded.

        An FBX stores only a PATH, so a texture moved or renamed since export
        will not resolve. Those materials fall back to their flat colour and
        are listed in `texture_report` so the tool can say WHICH file is
        missing rather than just looking wrong.
        """
        try:
            from PIL import Image
        except ImportError:
            self.texture_report.append(("*", "Pillow not installed", "skipped"))
            return

        for entry in self._ranges:
            material = entry["material"]
            path = material.get("texture")
            name = material.get("name", "?")
            if not path:
                continue
            resolved = None
            if self.model_path:
                import fbx_loader
                resolved = fbx_loader.resolve_texture(path, self.model_path)
            if not resolved:
                base = os.path.basename(str(path).replace("\\", "/"))
                self.texture_report.append((name, base, "MISSING"))
                continue
            try:
                image = Image.open(resolved).convert("RGBA")
                # FBX/OpenGL disagree on V direction; flip once at upload.
                image = image.transpose(Image.FLIP_TOP_BOTTOM)
                data = np.asarray(image, dtype=np.uint8)
                tex = glGenTextures(1)
                glBindTexture(GL_TEXTURE_2D, tex)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, image.width,
                             image.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, data)
                entry["texture"] = tex
                self.texture_report.append(
                    (name, os.path.basename(resolved),
                     f"{image.width}x{image.height}"))
            except Exception as exc:                  # noqa: BLE001
                self.texture_report.append(
                    (name, os.path.basename(str(resolved)),
                     f"FAILED {type(exc).__name__}"))

    def _draw_mesh(self) -> None:
        glEnable(GL_LIGHTING)
        glVertexPointer(3, GL_FLOAT, 0, self._positions)
        glNormalPointer(GL_FLOAT, 0, self._normals)
        glColorPointer(3, GL_FLOAT, 0, self._colours)
        glTexCoordPointer(2, GL_FLOAT, 0, self._uvs)

        for entry in self._ranges:
            tex = entry.get("texture")
            if tex:
                glEnable(GL_TEXTURE_2D)
                glBindTexture(GL_TEXTURE_2D, tex)
                # Modulate so the texture still receives the scene lighting.
                glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE)
                glColor3f(1.0, 1.0, 1.0)
                glDisableClientState(GL_COLOR_ARRAY)
                glEnableClientState(GL_TEXTURE_COORD_ARRAY)
            glDrawArrays(GL_TRIANGLES, entry["first"], entry["count"])
            if tex:
                glDisable(GL_TEXTURE_2D)
                glDisableClientState(GL_TEXTURE_COORD_ARRAY)
                glEnableClientState(GL_COLOR_ARRAY)

    def _draw_grid(self) -> None:
        glDisable(GL_LIGHTING)
        # Through the model origin so the gimbal and mesh sit on the plane
        # instead of hovering above a "table" under the enclosure.
        z = 0.0
        extent = self.GRID_HALF * self.GRID_STEP
        glBegin(GL_LINES)
        for i in range(-self.GRID_HALF, self.GRID_HALF + 1):
            t = i * self.GRID_STEP
            glColor3f(*(GRID_CENTRE if i == 0 else GRID_COLOUR))
            glVertex3f(-extent, t, z); glVertex3f(extent, t, z)
            glVertex3f(t, -extent, z); glVertex3f(t, extent, z)
        glEnd()
        glEnable(GL_LIGHTING)

    # Axis colours are shared with the arcs so "red = X = roll" holds
    # everywhere in the view.
    AXIS_X = (1.0, 0.36, 0.36)
    AXIS_Y = (0.36, 1.0, 0.56)
    AXIS_Z = (0.43, 0.71, 1.0)

    def _draw_axes(self) -> None:
        glDisable(GL_LIGHTING)
        glLineWidth(2.5)
        # Labels are the IMU axes. When axis_basis is set (face remapping
        # preview), the arrows follow the remapped directions in body space;
        # the enclosure mesh itself is not rotated by that basis.
        # "X FWD" / "Z UP" are only true at rest -- once the device is pitched
        # they contradict the geometry the user is looking at. The nominal
        # meaning lives in the fixed world triad instead.
        x_label = "+X"
        if self.axis_basis is not None and self.axis_forward_face is not None:
            # +X is the designated forward/travel axis; the face in parens is
            # the enclosure face it exits, not a world direction. Spelling out
            # "... face" stops it reading as "forward = LEFT direction".
            x_label = f"+X = FWD (out {self.axis_forward_face} face)"
        raw = (((2.0, 0, 0), self.AXIS_X, x_label),
               ((0, 1.6, 0), self.AXIS_Y, "+Y"),
               ((0, 0, 1.4), self.AXIS_Z, "+Z"))
        axes = []
        for vec, colour, label in raw:
            if self.axis_basis is not None:
                m = self.axis_basis
                vec = (m[0][0] * vec[0] + m[0][1] * vec[1] + m[0][2] * vec[2],
                       m[1][0] * vec[0] + m[1][1] * vec[1] + m[1][2] * vec[2],
                       m[2][0] * vec[0] + m[2][1] * vec[1] + m[2][2] * vec[2])
            axes.append((vec, colour, label))
        glBegin(GL_LINES)
        for vec, colour, _label in axes:
            glColor3f(*colour)
            glVertex3f(0, 0, 0); glVertex3f(*vec)
        glEnd()

        # Arrowheads, so the POSITIVE direction of each axis is unambiguous.
        for vec, colour, _label in axes:
            self._draw_arrow_head(vec, colour)

        glLineWidth(1.0)
        glEnable(GL_LIGHTING)

        for vec, colour, label in axes:
            tip = tuple(c * 1.16 for c in vec)
            self._draw_label(label, tip, colour)

    def _draw_ublox_axes(self) -> None:
        """Dotted Ublox triad on AIR, in the ICM Accel body frame.

        Nithin's chip figures: NEO-M8U shares ICM +X and flips +Y/+Z. This is
        a geometric overlay only -- USB Accel is ICM; Ublox ESF is not streamed
        here. ReXgen 2 must never enable this path.
        """
        # Slightly longer than ICM so the two triads stay distinguishable.
        scale = 1.85
        axes = (
            ((scale * 1.0, 0.0, 0.0), self.AXIS_X, "u+X"),
            ((0.0, scale * -1.0, 0.0), self.AXIS_Y, "u+Y"),
            ((0.0, 0.0, scale * -1.0), self.AXIS_Z, "u+Z"),
        )
        glDisable(GL_LIGHTING)
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(2, 0x00FF)          # dashed / dotted
        glLineWidth(2.0)
        glBegin(GL_LINES)
        for vec, colour, _label in axes:
            glColor3f(colour[0] * 0.9, colour[1] * 0.9, colour[2] * 0.9)
            glVertex3f(0, 0, 0)
            glVertex3f(*vec)
        glEnd()
        glDisable(GL_LINE_STIPPLE)
        glLineWidth(1.0)
        glEnable(GL_LIGHTING)

        for vec, colour, label in axes:
            tip = tuple(c * 1.12 for c in vec)
            self._draw_label(label, tip, colour, scale=0.14)

    def _nearest_grid_corner(self):
        """The grid corner closest to the camera, so the triad stays in front.

        A fixed corner would swing behind the model as you orbit. Rather than
        pin it to one, pick whichever corner is nearest right now -- it stays
        legible from every angle, and because all four are symmetric about the
        origin the triad never appears to drift.
        """
        extent = self.GRID_HALF * self.GRID_STEP
        z = 0.0
        # Same rotations _render_scene applies, in the same order.
        elevation = math.radians(self.elevation + 90.0)
        azimuth = math.radians(self.azimuth)
        cos_e, sin_e = math.cos(elevation), math.sin(elevation)
        cos_a, sin_a = math.cos(azimuth), math.sin(azimuth)

        best, best_depth = None, None
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                x, y = sx * extent, sy * extent
                # rot_z(azimuth)
                rx = x * cos_a - y * sin_a
                ry = x * sin_a + y * cos_a
                # rot_x(elevation)
                rz = ry * sin_e + z * cos_e
                # Larger z after the view translation means nearer the camera.
                if best_depth is None or rz > best_depth:
                    best_depth, best = rz, (x, y, z)
        return best

    def _draw_world_triad(self) -> None:
        """Small reference triad, parked below the model.

        FWD/LEFT/UP use the same leveled basis as the body arrows (face remap +
        manual offset), so corner FWD matches device +X after auto-level. It
        does NOT follow live attitude -- a stable reference while the body
        arrows swing with the device; the two coincide at the rest pose. With
        no mapping it falls back to true grid FWD/LEFT/UP. (The nav cube is
        separate and unaffected -- it still indicates the six device faces.)
        """
        origin = self._nearest_grid_corner()
        length = 0.55
        axes = [((length, 0, 0), self.AXIS_X, "FWD"),
                ((0, length, 0), self.AXIS_Y, "LEFT"),
                ((0, 0, length), self.AXIS_Z, "UP")]
        m = self.world_triad_basis
        if m is not None:
            axes = [
                ((m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
                  m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
                  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]),
                 colour, label)
                for v, colour, label in axes]

        glDisable(GL_LIGHTING)
        glLineWidth(2.0)
        glBegin(GL_LINES)
        for vec, colour, _label in axes:
            glColor3f(colour[0] * 0.85, colour[1] * 0.85, colour[2] * 0.85)
            glVertex3f(*origin)
            glVertex3f(origin[0] + vec[0], origin[1] + vec[1],
                       origin[2] + vec[2])
        glEnd()
        glLineWidth(1.0)
        glEnable(GL_LIGHTING)

        for vec, colour, label in axes:
            tip = (origin[0] + vec[0] * 1.35, origin[1] + vec[1] * 1.35,
                   origin[2] + vec[2] * 1.35)
            self._draw_label(label, tip, colour, scale=0.13)

    def _draw_arrow_head(self, vec, colour) -> None:
        """Cone-ish head at the tip of an axis, marking its + direction."""
        length = math.sqrt(sum(c * c for c in vec)) or 1.0
        direction = tuple(c / length for c in vec)
        # Any vector not parallel to direction works as a seed for the basis.
        seed = (0.0, 0.0, 1.0) if abs(direction[2]) < 0.9 else (1.0, 0.0, 0.0)
        side = np.cross(direction, seed)
        side = side / (np.linalg.norm(side) or 1.0)
        other = np.cross(direction, side)
        base = tuple(c * (length - 0.16) for c in direction)
        glColor3f(*colour)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(*vec)
        for step in range(9):
            t = math.radians(step * 45.0)
            offset = side * math.cos(t) * 0.055 + other * math.sin(t) * 0.055
            glVertex3f(base[0] + offset[0], base[1] + offset[1],
                       base[2] + offset[2])
        glEnd()

    # ------------------------------------------------------------- labelling

    # Labels carry live values, so their text changes constantly. The cache is
    # bounded and evicts oldest-first; without that, sensor noise nudging a
    # reading by 0.1 deg minted a new GL texture several times a second and
    # never freed one -- a texture leak that showed up as the view stuttering
    # while the device sat still.
    LABEL_CACHE_LIMIT = 96

    def _label_texture(self, text: str, colour):
        """Cache a small RGBA texture holding `text`, drawn once with Pillow."""
        key = (text, colour)
        cached = self._label_cache.get(key)
        if cached is not None:
            # Refresh recency for the eviction order.
            self._label_cache.move_to_end(key)
            return cached

        while len(self._label_cache) >= self.LABEL_CACHE_LIMIT:
            _old_key, old = self._label_cache.popitem(last=False)
            if old:
                try:
                    glDeleteTextures([old[0]])
                except Exception:                     # noqa: BLE001
                    pass
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            self._label_cache[key] = None
            return None
        try:
            font = ImageFont.truetype("consolab.ttf", 40)
        except OSError:
            try:
                font = ImageFont.truetype("arialbd.ttf", 40)
            except OSError:
                font = ImageFont.load_default()

        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        box = probe.textbbox((0, 0), text, font=font)
        pad = 8
        width = max(box[2] - box[0] + pad * 2, 2)
        height = max(box[3] - box[1] + pad * 2, 2)
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        rgb = tuple(int(max(0.0, min(1.0, c)) * 255) for c in colour)
        # Dark outline keeps the label readable against the model or the grid.
        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            draw.text((pad - box[0] + dx, pad - box[1] + dy), text,
                      font=font, fill=(8, 10, 13, 230))
        draw.text((pad - box[0], pad - box[1]), text, font=font,
                  fill=rgb + (255,))
        image = image.transpose(Image.FLIP_TOP_BOTTOM)

        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE,
                     np.asarray(image, dtype=np.uint8))
        entry = (tex, width, height)
        self._label_cache[key] = entry
        return entry

    def _draw_label(self, text: str, position, colour, scale: float = 0.22):
        """Draw `text` at a world position as a camera-facing billboard.

        The quad's axes come from the current modelview matrix: its upper-left
        3x3 transposed gives the camera's right and up vectors in world space,
        so the label stays readable from any orbit angle.
        """
        entry = self._label_texture(text, colour)
        if not entry:
            return
        tex, width, height = entry
        modelview = glGetFloatv(GL_MODELVIEW_MATRIX)
        right = (modelview[0][0], modelview[1][0], modelview[2][0])
        up = (modelview[0][1], modelview[1][1], modelview[2][1])

        half_w = scale * (width / height) * 0.5
        half_h = scale * 0.5
        cx, cy, cz = position
        corners = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append((
                cx + right[0] * half_w * sx + up[0] * half_h * sy,
                cy + right[1] * half_w * sx + up[1] * half_h * sy,
                cz + right[2] * half_w * sx + up[2] * half_h * sy))

        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_DEPTH_TEST)          # labels always readable
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE)
        glColor4f(1, 1, 1, 1)
        glBegin(GL_QUADS)
        for (corner, uv) in zip(corners, ((0, 0), (1, 0), (1, 1), (0, 1))):
            glTexCoord2f(*uv)
            glVertex3f(*corner)
        glEnd()
        glEnable(GL_DEPTH_TEST)
        glDisable(GL_BLEND)
        glDisable(GL_TEXTURE_2D)
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE)
        glEnable(GL_LIGHTING)

    def _draw_rotation_arcs(self) -> None:
        """Pitch/roll/yaw as swept arcs, driven by the DEVICE's own channels.

        One ring per rotation axis, colour-matched to the axis arrows:
            roll  -> about X -> red
            pitch -> about Y -> green
            yaw   -> about Z -> blue

        Each ring is a faint full circle (the reference) plus a bright arc
        swept from zero to the reported angle, with a marker at the end. Drawn
        in the LEVEL frame, not the device frame, so an arc reads as "how far
        from level about this axis" -- all three legible at once.
        """
        if not self.attitude_angles:
            return
        roll, pitch, yaw = self.attitude_angles
        radius = 1.55
        specs = (
            # angle, plane basis (u, v) with the rotation axis as the normal,
            # colour matched to that axis, and the name shown at the arc end
            # INVARIANT: each arc must sweep the same way its axis actually
            # moves, so the end marker lands exactly on that body axis.
            #   roll  : rot_x(+roll)  takes +Y -> +Z
            #   pitch : rot_y(-pitch) takes +X -> +Z   (nose-up positive)
            #   yaw   : rot_z(+yaw)   takes +X -> +Y
            # The pitch pair was originally (+Z, +X), which swept the OPPOSITE
            # way to the model -- the body pitched nose-up while its arc ran
            # nose-down, and it read as the firmware being inverted when the
            # firmware was correct. test_orientation.py guards this now.
            (roll, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), self.AXIS_X, "ROLL"),
            (pitch, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), self.AXIS_Y, "PITCH"),
            (yaw, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), self.AXIS_Z, "YAW"),
        )
        labels = []

        glDisable(GL_LIGHTING)
        for angle, u, v, colour, name in specs:
            if angle is None:
                continue
            # faint reference ring
            glLineWidth(1.0)
            glColor3f(colour[0] * 0.30, colour[1] * 0.30, colour[2] * 0.30)
            glBegin(GL_LINE_LOOP)
            for step in range(72):
                t = math.radians(step * 5.0)
                c, s = math.cos(t) * radius, math.sin(t) * radius
                glVertex3f(u[0] * c + v[0] * s, u[1] * c + v[1] * s,
                           u[2] * c + v[2] * s)
            glEnd()

            # swept arc from 0 to the reported angle
            glLineWidth(4.0)
            glColor3f(*colour)
            steps = max(2, int(abs(angle) / 2.0) + 2)
            glBegin(GL_LINE_STRIP)
            for i in range(steps + 1):
                t = math.radians(angle * i / steps)
                c, s = math.cos(t) * radius, math.sin(t) * radius
                glVertex3f(u[0] * c + v[0] * s, u[1] * c + v[1] * s,
                           u[2] * c + v[2] * s)
            glEnd()

            # marker at the current angle
            t = math.radians(angle)
            c, s = math.cos(t) * radius, math.sin(t) * radius
            point = (u[0] * c + v[0] * s, u[1] * c + v[1] * s,
                     u[2] * c + v[2] * s)
            glPointSize(8.0)
            glBegin(GL_POINTS)
            glVertex3f(*point)
            glEnd()
            # spoke to the marker so tiny angles stay visible
            glLineWidth(1.5)
            glBegin(GL_LINES)
            glVertex3f(0.0, 0.0, 0.0)
            glVertex3f(*point)
            glEnd()

            # Push the label out along the arc's own normal as well as
            # radially. At angle 0 every arc's marker sits on its u-axis, so
            # without this the YAW label lands on top of the X axis label.
            normal = np.cross(u, v)
            offset = tuple(point[i] * 1.16 + float(normal[i]) * 0.22
                           for i in range(3))
            # Quantised to whole degrees: 0.1 deg of jitter is not
            # readable at this size and only churns the texture cache.
            #
            # Collapse negative zero. A value hovering either side of 0 formats
            # as "-0" then "+0" and the label visibly flickers -- most obvious
            # on yaw, which sits at 0 until a heading source exists.
            shown = round(angle)
            if shown == 0:
                shown = 0.0
            labels.append((f"{name} {shown:+.0f}", offset, colour))

        glLineWidth(1.0)
        glPointSize(1.0)
        glEnable(GL_LIGHTING)

        # Labels last so they are not overdrawn by the arcs.
        for text, position, colour in labels:
            self._draw_label(text, position, colour, scale=0.18)

    def _draw_gravity(self) -> None:
        """Negated accelerometer vector -- points at the floor. See mesh3d."""
        vector = np.asarray(self.gravity, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            return
        direction = -vector / norm * 1.5
        glDisable(GL_LIGHTING)
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(2, 0xAAAA)
        glColor3f(0.96, 0.84, 0.43)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(*direction)
        glEnd()
        glDisable(GL_LINE_STIPPLE)
        glEnable(GL_LIGHTING)

    def _blit_downsampled(self) -> None:
        """Draw the supersampled texture as a full-screen quad (the AA step)."""
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self._colour_tex)
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
        glOrtho(0, 1, 0, 1, -1, 1)
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
        glColor3f(1, 1, 1)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(0, 0)
        glTexCoord2f(1, 0); glVertex2f(1, 0)
        glTexCoord2f(1, 1); glVertex2f(1, 1)
        glTexCoord2f(0, 1); glVertex2f(0, 1)
        glEnd()
        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW); glPopMatrix()
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_DEPTH_TEST)

    @staticmethod
    def _perspective(fov_y: float, aspect: float, near: float,
                     far: float) -> None:
        top = near * math.tan(math.radians(fov_y) / 2.0)
        right = top * aspect
        glFrustum(-right, right, -top, top, near, far)


def available() -> bool:
    """True when a GL widget can plausibly be created."""
    try:
        import OpenGL  # noqa: F401
        import pyopengltk  # noqa: F401
        return True
    except Exception:
        return False
