"""The "Motion" tab of a tracking preset: clip picker, rollover lock and reference ghost."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import viser

from ._ghost import MotionGhost
from .panel import ViserPanel

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .play_viewer_base import PlayViewerBase
    from .scene import ViserScene


class MotionPanel(ViserPanel):
    """Tab shown only when the env has a ``"motion"`` command term.

    The reference ghost works in either viewer. Playback (clip picker and
    rollover lock) changes the episode, so it needs ``playback``: the
    play viewer that owns the step loop and queues the change. The env's
    own viewer passes ``None`` and keeps the eval episodes untouched.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        env: World,
        scene: ViserScene,
        playback: PlayViewerBase | None,
    ):
        self._server = server
        self._env = env
        self._scene = scene
        self._playback = playback
        look = scene.scene_config
        # No-op when the env has no 'motion' command (locomotion / getup presets).
        self._ghost = MotionGhost(server, env, color=look.ghost_color, opacity=look.ghost_opacity)

    def _motion_command(self) -> Any:
        return dict(self._env.command_manager.iter_terms()).get("motion")

    def build(self, tabs: Any) -> None:
        motion_cmd = self._motion_command()
        if motion_cmd is None:
            return
        with tabs.add_tab("Motion", icon=viser.Icon.PLAYER_PLAY):
            if self._playback is not None:
                self._build_playback(motion_cmd)
            # Ghost controls only when the ghost is active (MJCF meshes loaded).
            if self._ghost.is_active:
                self._build_ghost_controls()

    def _build_playback(self, motion_cmd: Any) -> None:
        playback = self._playback
        # Lock defaults ON for interactive eval — otherwise short clips
        # (e.g. walking1 at 1.28s vs a 10s episode) teleport ~8x per
        # episode which ruins visualization. Using the same ``_set_motion_lock``
        # path the checkbox uses also suspends the tracking-termination
        # terms, so the episode stays alive while the clip loops. Flip
        # at runtime via the "Lock motion" checkbox below.
        playback._set_motion_lock(True)

        clip_names = list(motion_cmd.motion_names)
        n_clips = motion_cmd._n_motions
        # Reflect whichever clip env 0 is currently tracking so the
        # dropdown's initial value matches sim state.
        current_idx = int(motion_cmd.motion_ids[0].item())
        current_idx = max(0, min(current_idx, n_clips - 1))

        with self._server.gui.add_folder("Playback"):
            lock_cb = self._server.gui.add_checkbox(
                "Lock motion (loop without teleport)",
                initial_value=True,
                hint=(
                    "When ON, motion-end rollover rewinds the clip "
                    "cursor without re-writing sim state, so short "
                    "clips loop smoothly instead of teleporting the "
                    "robot every cycle."
                ),
            )

            @lock_cb.on_update
            def _on_lock(event) -> None:
                playback.request_set_motion_lock(event.target.value)

            if n_clips > 1:
                dropdown = self._server.gui.add_dropdown(
                    "Clip",
                    options=clip_names,
                    initial_value=clip_names[current_idx],
                    hint=(
                        "Switch the clip being tracked by every env. "
                        "Takes effect next step; the robot holds its "
                        "current pose and starts following the new "
                        "reference from frame 0."
                    ),
                )

                @dropdown.on_update
                def _on_clip(event) -> None:
                    playback.request_set_motion_clip(clip_names.index(event.target.value))

    def _build_ghost_controls(self) -> None:
        ghost = self._ghost
        with self._server.gui.add_folder("Reference ghost"):
            ghost_cb = self._server.gui.add_checkbox(
                "Show",
                initial_value=True,
                hint=(
                    "Translucent silhouette of the motion-reference "
                    "robot pose, drawn alongside the live robot so "
                    "tracking error is visible at a glance."
                ),
            )
            ghost_cb.on_update(lambda event: ghost.set_visible(event.target.value))

            anchor_cb = self._server.gui.add_checkbox(
                "Anchor to robot",
                initial_value=True,
                hint=(
                    "On: the reference is placed at the robot's xy and "
                    "heading, as the body tracking terms compare it, so "
                    "pose, height and tilt errors show. Off: the reference "
                    "stays on the clip's own world trajectory, so the "
                    "robot's world drift (the anchor terms) shows."
                ),
            )
            anchor_cb.on_update(lambda event: ghost.set_anchor_to_robot(event.target.value))

            ghost_op = self._server.gui.add_slider("Opacity", min=0.0, max=1.0, step=0.05, initial_value=0.35)
            ghost_op.on_update(lambda event: ghost.set_opacity(event.target.value))

    def after_render(self) -> None:
        self._ghost.update(self._scene.env_idx, self._scene.scene_offset)
