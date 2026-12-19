"""Reward-term plots and the debug-shape queue, as viewer panels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import viser

from .panel import ViserPanel
from .term_plotter import ViserTermPlotter

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .scene import ViserScene


class RewardPlotPanel(ViserPanel):
    """A "Rewards" tab plotting every reward term of the followed env."""

    def __init__(self, server: viser.ViserServer, env: World, scene: ViserScene):
        self._server = server
        self._env = env
        self._scene = scene
        self._plotter: ViserTermPlotter | None = None

    def build(self, tabs: Any) -> None:
        """One plot line per term of the reward config (not ``rew_buf_per_type``)."""
        reward_names = list(self._env.reward_manager.reward_terms.keys())
        with tabs.add_tab("Rewards", icon=viser.Icon.CHART_LINE):
            self._plotter = ViserTermPlotter(self._server, reward_names, name="Reward", env_idx=self._scene.env_idx)

    def on_tick(self, paused: bool) -> None:
        if paused or self._plotter is None:
            return
        env_idx = self._scene.env_idx
        self._plotter.update({name: float(t[env_idx]) for name, t in self._env.rew_buf_per_type.items()})

    def on_env_switch(self) -> None:
        """Clear histories when the followed env changes."""
        if self._plotter is not None:
            self._plotter.clear_histories()
            self._plotter.update_env_idx(self._scene.env_idx)

    def on_reset(self) -> None:
        self.on_env_switch()

    def cleanup(self) -> None:
        if self._plotter is not None:
            self._plotter.cleanup()


class DebugShapeQueue(ViserPanel):
    """Drops debug shapes queued for an earlier frame or another env."""

    def __init__(self, scene: ViserScene):
        self._scene = scene

    def before_render(self) -> None:
        self._scene.clear_debug()

    def on_env_switch(self) -> None:
        self._scene.clear_debug()


class CommandMarkers(ViserPanel):
    """A small sphere at every place a command term names in the world.

    Any command term that names a place in the world says so through
    ``CommandTerm.get_marker_positions_w``. Asking the term rather than
    matching on its name is what makes this work for a term the viewer
    has never heard of. Spheres go through the scene's debug queue,
    which applies the camera-tracking offset, so a marker stays put
    relative to the rendered robot.
    """

    _RADIUS = 0.03
    _COLORS = ((255, 80, 80), (80, 160, 255), (120, 220, 120), (240, 200, 80))

    def __init__(self, env: World, scene: ViserScene):
        self._env = env
        self._scene = scene

    def before_render(self) -> None:
        env_idx = self._scene.env_idx
        for order, (_, term) in enumerate(self._env.command_manager.iter_terms()):
            positions = term.get_marker_positions_w()
            if positions is None:
                continue
            self._scene.add_sphere(
                position=positions[env_idx].detach().cpu().numpy(),
                radius=self._RADIUS,
                # One colour per term, so two arms reaching for two
                # targets do not both get a red dot.
                color=self._COLORS[order % len(self._COLORS)],
            )
