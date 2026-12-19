"""Command and measured velocity arrows drawn above the tracked body.

Green: the commanded planar velocity (``lin_vel_x`` / ``lin_vel_y``
command columns). Orange: the tracked body's measured planar velocity.
A sphere shows the commanded yaw rate (magenta positive, cyan negative).
Both arrows are in the body's heading frame rotated to world.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh
import viser

from ._geometry import colored, quat_shortest_arc, unit_arrow_meshes
from .panel import ViserPanel

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .scene import ViserScene


_ANG_VEL_POS_COLOR = (200, 50, 200)
_ANG_VEL_NEG_COLOR = (50, 200, 200)

_ARROW_LENGTH_SCALE = 0.5
_MAX_ARROW_LENGTH = 1.0
_ARROW_LENGTH_BUCKETS = 12  # length quantization steps; in-place pose updates between rebuilds
_ARROW_Z_OFFSET = 0.8  # Above the robot's head for humanoids.
_ANG_VEL_THRESHOLD = 0.05

_ARROW_SHAFT_RADIUS = 0.015
_ARROW_HEAD_RADIUS = 0.035
_SHAFT_LENGTH_RATIO = 0.75
_HEAD_LENGTH_RATIO = 0.25


class VelocityArrows(ViserPanel):
    """Command / measured velocity arrows and the yaw-rate sphere."""

    def __init__(self, server: viser.ViserServer, env: World, scene: ViserScene, show_measured: bool = True):
        self._server = server
        self._env = env
        self._scene = scene
        self._show_measured = show_measured
        # Each is (shaft_handle, head_handle, length_bucket) or None.
        self._cmd_handles: tuple | None = None
        self._measured_handles: tuple | None = None
        self._ang_vel_handle: tuple | None = None

    def after_render(self) -> None:
        tracked = self._scene.get_tracked_body_data()
        if tracked is None:
            return

        origin = tracked.position + tracked.scene_offset
        origin[2] += _ARROW_Z_OFFSET

        cmd_manager = self._env.command_manager
        columns = {col for _, term in cmd_manager.iter_terms() for col in term.column_names}
        env_idx = self._scene.env_idx
        cmd_vx = cmd_manager.lin_vel_x if "lin_vel_x" in columns else None
        cmd_vy = cmd_manager.lin_vel_y if "lin_vel_y" in columns else None
        cmd_ang = cmd_manager.ang_vel if "ang_vel" in columns else None
        look = self._scene.scene_config

        if cmd_vx is not None and cmd_vy is not None:
            self._cmd_handles = self._draw_arrow(
                origin,
                float(cmd_vx[env_idx]),
                float(cmd_vy[env_idx]),
                tracked.yaw,
                look.command_arrow_color,
                "/overlay/cmd_arrow",
                self._cmd_handles,
            )

        if self._show_measured and tracked.body_velocity is not None:
            origin_measured = origin.copy()
            origin_measured[2] -= 0.05  # Slightly below the command arrow.
            self._measured_handles = self._draw_arrow(
                origin_measured,
                float(tracked.body_velocity[0]),
                float(tracked.body_velocity[1]),
                tracked.yaw,
                look.actual_arrow_color,
                "/overlay/actual_arrow",
                self._measured_handles,
            )

        if cmd_ang is not None:
            self._ang_vel_handle = self._draw_ang_vel(origin, float(cmd_ang[env_idx]), self._ang_vel_handle)

    def _draw_arrow(
        self,
        origin: np.ndarray,
        vel_x: float,
        vel_y: float,
        yaw: float,
        color: tuple[int, int, int],
        name: str,
        old_handles: tuple | None,
    ) -> tuple | None:
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        world_vx = cos_yaw * vel_x - sin_yaw * vel_y
        world_vy = sin_yaw * vel_x + cos_yaw * vel_y
        magnitude = np.sqrt(world_vx**2 + world_vy**2)

        if magnitude < 1e-4:
            if old_handles is not None:
                old_handles[0].remove()
                old_handles[1].remove()
            return None

        direction = np.array([world_vx, world_vy, 0.0]) / magnitude
        rot_quat = quat_shortest_arc(np.array([0.0, 0.0, 1.0]), direction)

        # A remove + add round-trip blinks in the browser, so the meshes
        # are rebuilt only when the arrow LENGTH crosses a quantization
        # bucket; position and orientation mutate in place every frame.
        raw_length = min(_MAX_ARROW_LENGTH, magnitude * _ARROW_LENGTH_SCALE)
        bucket = max(1, round(raw_length / _MAX_ARROW_LENGTH * _ARROW_LENGTH_BUCKETS))
        arrow_length = bucket / _ARROW_LENGTH_BUCKETS * _MAX_ARROW_LENGTH

        shaft_length = _SHAFT_LENGTH_RATIO * arrow_length
        head_pos = origin + direction * shaft_length
        if old_handles is not None and old_handles[2] == bucket:
            shaft_h, head_h = old_handles[0], old_handles[1]
            shaft_h.position = tuple(origin)
            shaft_h.wxyz = tuple(rot_quat)
            head_h.position = tuple(head_pos)
            head_h.wxyz = tuple(rot_quat)
            return old_handles

        if old_handles is not None:
            old_handles[0].remove()
            old_handles[1].remove()
        shaft_mesh, head_mesh = unit_arrow_meshes()
        shaft_h = self._server.scene.add_mesh_trimesh(
            name=f"{name}/shaft",
            mesh=colored(shaft_mesh, color),
            position=tuple(origin),
            wxyz=tuple(rot_quat),
            scale=(_ARROW_SHAFT_RADIUS, _ARROW_SHAFT_RADIUS, shaft_length),
        )
        head_h = self._server.scene.add_mesh_trimesh(
            name=f"{name}/head",
            mesh=colored(head_mesh, color),
            position=tuple(head_pos),
            wxyz=tuple(rot_quat),
            scale=(_ARROW_HEAD_RADIUS, _ARROW_HEAD_RADIUS, _HEAD_LENGTH_RATIO * arrow_length),
        )
        return (shaft_h, head_h, bucket)

    def _draw_ang_vel(self, origin: np.ndarray, ang_vel: float, old_handle: Any) -> Any:
        if abs(ang_vel) < _ANG_VEL_THRESHOLD:
            if old_handle is not None:
                old_handle[0].remove()
            return None
        color = _ANG_VEL_POS_COLOR if ang_vel > 0 else _ANG_VEL_NEG_COLOR
        # Same anti-blink treatment as the arrows: rebuild the mesh only
        # when the quantized radius or the spin direction changes.
        radius = 0.03 + 0.03 * round(min(1.0, abs(ang_vel)) * 8) / 8
        pos = origin.copy()
        pos[2] += 0.15
        if old_handle is not None and old_handle[1] == (radius, color):
            old_handle[0].position = tuple(pos)
            return old_handle
        if old_handle is not None:
            old_handle[0].remove()
        handle = self._server.scene.add_mesh_trimesh(
            name="/overlay/ang_vel",
            mesh=colored(trimesh.creation.icosphere(subdivisions=2, radius=radius), color),
            position=tuple(pos),
        )
        return (handle, (radius, color))
