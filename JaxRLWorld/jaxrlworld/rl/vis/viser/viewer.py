"""The env's own viser viewer, for batch runs.

Passive: the environment steps itself and calls :meth:`advance` from its
physics step; this viewer never steps the simulation. It shows the same
panels as the interactive :class:`ViserPlayViewer` (see
``viewer_panels.py``), minus what needs the play viewer's step loop.

Works with any simulator through SimulatorBridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import viser

from jaxrlworld.rl.envs.lifecycle import LifecycleEvent

from .bridge import SimulatorBridge
from .panel import ViserPanel
from .scene import ViserScene
from .scene_config import ViserSceneConfig
from .viewer_panels import standard_panels

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

# Panels with a status readout (inspect, camera) refresh every this many
# rendered frames — about 6 Hz at the default 30 Hz render rate.
_STATUS_EVERY_N_FRAMES = 5


@dataclass
class ViserViewerConfig:
    """Configuration for the Viser viewer."""

    port: int = 8080
    share: bool = True
    label: str = "SimForge"
    update_every_n_steps: int = 2  # 30Hz at 60Hz physics
    enable_reward_plots: bool = True
    enable_debug_viz: bool = False
    enable_command_arrows: bool = True
    enable_actual_vel_arrow: bool = True
    scene: ViserSceneConfig | None = None
    """Look of the 3D scene (ground / robot material / shadows). ``None`` →
    the ``"default"`` look in ``looks.py`` (the mjbatch look: warm grey
    checker, flat grey sky, sim-native robot colors)."""


class ViserVisualizationManager:
    """Passive Viser-based visualization manager. Call advance() every physics step."""

    def __init__(
        self,
        env: World,
        bridge: SimulatorBridge,
        config: ViserViewerConfig | None = None,
    ):
        self.env = env
        self.bridge = bridge
        self.config = config or ViserViewerConfig()

        self._step_counter = 0
        self._frame_counter = 0

        self.server = viser.ViserServer(port=self.config.port, label=self.config.label)
        if self.config.share:
            self.server.request_share_url()

        self.scene = ViserScene.create(self.server, self.bridge, scene_config=self.config.scene)
        self.scene.set_on_env_switch(self._on_env_switch)

        # The panels read the command, reward and observation managers.
        # The MuJoCo and PhysX envs build this viewer before those exist,
        # so the panels wait for them.
        self._panels: list[ViserPanel] = []
        if env.lifecycle.was_dispatched(LifecycleEvent.MANAGERS_READY):
            self._build_panels()
        else:
            env.lifecycle.on(LifecycleEvent.MANAGERS_READY, self._build_panels, name="viser_viewer_panels")

        print(f"[ViserViewer] Started on port {self.config.port}. Open the URL above to view.")

    def _build_panels(self) -> None:
        cfg = self.config
        self._panels = standard_panels(
            self.server,
            self.env,
            self.scene,
            reward_plots=cfg.enable_reward_plots,
            debug_shapes=cfg.enable_debug_viz,
            velocity_arrows=cfg.enable_command_arrows,
            measured_velocity=cfg.enable_actual_vel_arrow,
        )
        tabs = self.server.gui.add_tab_group()
        for panel in self._panels:
            panel.build(tabs)

    def _on_env_switch(self) -> None:
        for panel in self._panels:
            panel.on_env_switch()

    def setup(self) -> None:
        """Post-initialization setup (called after scene is built)."""
        pass

    def advance(self) -> None:
        """Called every physics step from the environment.

        Gates updates to reduce overhead (default: every 2 steps = 30Hz).
        """
        self._step_counter += 1
        if self._step_counter % self.config.update_every_n_steps != 0:
            return
        self._frame_counter += 1

        # A manual command override lands on the next env step.
        for panel in self._panels:
            panel.before_step()

        # Invalidate the bridge's per-frame cache so the first ``get_*``
        # call this tick re-fetches; later calls (scene.update, arrows,
        # tracked-body queries) share the result.
        self.scene.begin_frame()
        with self.server.atomic():
            for panel in self._panels:
                panel.before_render()
            self.scene.update()
            for panel in self._panels:
                panel.after_render()
            for panel in self._panels:
                panel.on_tick(paused=False)
            if self._frame_counter % _STATUS_EVERY_N_FRAMES == 0:
                for panel in self._panels:
                    panel.on_status()

    def start_recording(self) -> None:
        """Start video recording (placeholder)."""
        pass

    def stop_recording(self) -> None:
        """Stop video recording (placeholder)."""
        pass

    def close(self) -> None:
        """Release every panel's handles (the scene's included)."""
        for panel in self._panels:
            panel.cleanup()

    def reset(self, env_ids: Any = None) -> None:
        """Reset visualization state."""
        pass
