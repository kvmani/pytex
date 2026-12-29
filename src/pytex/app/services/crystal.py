"""The crystal viewer: a structure you can turn in your hands.

What it does
    Builds the three-dimensional scene of a structure — atoms, bonds, the unit
    cell, and any number of superimposed planes and directions — and sends it to
    the browser as geometry in Cartesian angstrom. The browser holds a camera and
    redraws on drag; nothing round-trips while the mouse is down.

When to use it
    To see what a plane or a direction actually *is* in a structure: which atoms
    a slip plane cuts, how a Burgers direction lies in it, how a family of planes
    is arranged around the cell. The calculator gives the numbers; this gives the
    picture the numbers describe.

The division of labour
    Every crystallographic decision is made here, in Python: which atoms exist,
    where the plane polygon is clipped, what a direction arrow's endpoints are,
    what colour a species takes. The browser receives finished vertices and
    applies a rotation and an orthographic divide — under fifty lines of viewing
    arithmetic, no crystallography. When a figure is exported, the camera comes
    back and :mod:`pytex.plotting.crystal3d` renders the same scene at
    publication quality, so the picture on screen and the figure in the paper are
    the same geometry seen the same way.

The operations live in private part modules (``_crystal_scene``,
``_crystal_orientation``, ``_crystal_kikuchi``, ``_crystal_render``) over
``_crystal_appearance`` and ``_crystal_camera``, and the examples in
``_crystal_examples``. Importing this module imports them all, which registers
the operations and examples.
"""

from __future__ import annotations

from pytex.app.services import _crystal_appearance as _crystal_appearance
from pytex.app.services import _crystal_camera as _crystal_camera
from pytex.app.services import _crystal_examples as _crystal_examples
from pytex.app.services import _crystal_kikuchi as _crystal_kikuchi
from pytex.app.services import _crystal_orientation as _crystal_orientation
from pytex.app.services import _crystal_render as _crystal_render
from pytex.app.services import _crystal_scene as _crystal_scene
from pytex.app.services._crystal_appearance import camera_angles_from_matrix
from pytex.app.services._crystal_camera import _EULER_CONVENTIONS as _EULER_CONVENTIONS
from pytex.app.services._crystal_camera import _euler_convention as _euler_convention
from pytex.app.services._crystal_camera import (
    camera_matrix_from_euler,
    euler_from_camera_matrix,
    orientation_overlay,
    scene_payload,
)

__all__ = [
    "camera_angles_from_matrix",
    "camera_matrix_from_euler",
    "euler_from_camera_matrix",
    "orientation_overlay",
    "scene_payload",
]
