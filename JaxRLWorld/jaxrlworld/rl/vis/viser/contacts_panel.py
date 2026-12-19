"""The "Contacts" tab: contact-sensor arrows plus the engine's own contacts."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import viser

from .contact_overlay import ContactForceOverlay
from .genesis_contact_overlay import GenesisContactOverlay
from .mjv_contact_overlay import MjvContactOverlay
from .panel import ViserPanel

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .scene import ViserScene


class ContactsPanel(ViserPanel):
    """Sensor-group arrows and engine-level contact markers in one tab.

    Each overlay gates on its own backend, so at most one of the two
    engine overlays has anything to show. Their controls go in one tab:
    built from the constructor they would land at the root of the panel
    and follow the viewer onto every other tab. The tab is skipped when
    no overlay applies.
    """

    def __init__(self, server: viser.ViserServer, env: World, scene: ViserScene):
        self._scene = scene
        self._overlays = (
            ContactForceOverlay(server, env),
            MjvContactOverlay(server, env),
            GenesisContactOverlay(server, env),
        )

    def build(self, tabs: Any) -> None:
        if not any(o.is_available for o in self._overlays):
            return
        with tabs.add_tab("Contacts"):
            for overlay in self._overlays:
                overlay.build_ui()

    def after_render(self) -> None:
        for overlay in self._overlays:
            overlay.update(self._scene.env_idx, self._scene.scene_offset)
