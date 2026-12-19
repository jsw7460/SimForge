"""The panel list both viser viewers are built from.

A feature is added to the viewers by adding it here; the two viewers
differ only in who steps the simulator and in the viewer-level knobs
passed below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import viser

from .camera_panel import ViserCameraPanel
from .command_panel import CommandsPanel
from .contacts_panel import ContactsPanel
from .dynamics_panel import DynamicsPanel
from .force_drag import ForceDragController
from .inspect_panel import InspectPanel
from .motion_panel import MotionPanel
from .overlays import CommandMarkers, DebugShapeQueue, RewardPlotPanel
from .panel import ViserPanel
from .velocity_arrows import VelocityArrows

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .play_viewer_base import PlayViewerBase
    from .scene import ViserScene


class SceneControlsPanel(ViserPanel):
    """The "Scene" tab the scene owns: env selector and camera tracking."""

    def __init__(self, scene: ViserScene):
        self._scene = scene

    def build(self, tabs: Any) -> None:
        self._scene.create_gui(tabs)

    def cleanup(self) -> None:
        self._scene.cleanup()


def standard_panels(
    server: viser.ViserServer,
    env: World,
    scene: ViserScene,
    *,
    playback: PlayViewerBase | None = None,
    reward_plots: bool = True,
    debug_shapes: bool = True,
    velocity_arrows: bool = True,
    measured_velocity: bool = True,
) -> list[ViserPanel]:
    """Every viewer panel, in tab order.

    Hook order follows list order, which matters on the render path:
    the debug queue is cleared before the command markers queue into it,
    and the force tool reads the scene offset ``scene.update`` just set.

    Args:
        playback: The play viewer, when it owns the step loop; enables
            the Motion tab's clip picker and rollover lock.
        reward_plots / debug_shapes / velocity_arrows / measured_velocity:
            The env viewer's ``ViserViewerConfig`` switches.
    """
    panels: list[ViserPanel] = [InspectPanel(server, env, scene), SceneControlsPanel(scene)]
    if reward_plots:
        panels.append(RewardPlotPanel(server, env, scene))
    panels += [
        CommandsPanel(server, env, scene),
        ViserCameraPanel(server, env, scene),
        ForceDragController(server, env, scene),
        ContactsPanel(server, env, scene),
        MotionPanel(server, env, scene, playback),
        DynamicsPanel(server, env, scene),
    ]
    if debug_shapes:
        panels.append(DebugShapeQueue(scene))
    panels.append(CommandMarkers(env, scene))
    if velocity_arrows:
        panels.append(VelocityArrows(server, env, scene, show_measured=measured_velocity))
    return panels
