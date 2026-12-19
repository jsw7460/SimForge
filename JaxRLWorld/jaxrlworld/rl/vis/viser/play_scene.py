"""The recipe for the play viewer's 3D scene.

Each simulator's eval initializer returns one from ``create_play_scene``:
its :class:`SimulatorBridge` and the look. The play viewer builds the
:class:`ViserScene` from it once its server exists. The env's own viewer
builds the same ``ViserScene`` from the same bridge, so both viewers
render every backend through one path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import viser

from .scene import ViserScene

if TYPE_CHECKING:
    from .bridge import SimulatorBridge
    from .scene_config import ViserSceneConfig


class BridgePlayScene:
    """A simulator bridge plus the look to render it with."""

    def __init__(self, bridge: SimulatorBridge, scene_config: ViserSceneConfig | None = None):
        self.bridge = bridge
        self.scene_config = scene_config

    def create(self, server: viser.ViserServer) -> ViserScene:
        return ViserScene.create(server, self.bridge, scene_config=self.scene_config)
