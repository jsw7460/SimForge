"""One feature of a viser viewer: its GUI and the moments it runs.

Both viewers (the env's passive :class:`ViserVisualizationManager` and the
interactive :class:`ViserPlayViewer`) hold a list of panels and call the
hooks below; a feature is written once and added to a viewer by putting
it in that list. Every hook is a no-op here, so a panel overrides only
the moments it uses.

Threads. ``before_render`` / ``after_render`` run on the frame's render
path with the simulator locked and inside ``server.atomic()``; the other
hooks run on the viewer's main loop. The passive viewer has a single
thread and calls everything from the env's step.
"""

from __future__ import annotations

from typing import Any


class ViserPanel:
    """Base class of a viewer feature. Override the hooks it needs."""

    def build(self, tabs: Any) -> None:
        """Add this panel's GUI to the viewer's tab group (may add nothing)."""

    def before_step(self) -> None:
        """Main loop, before the viewer steps the simulator (play viewer only)."""

    def on_tick(self, paused: bool) -> None:
        """Main loop, once per viewer tick."""

    def on_status(self) -> None:
        """Main loop, whenever the viewer refreshes its status readout."""

    def before_render(self) -> None:
        """Render path, before the scene pulls body poses (queue debug shapes here)."""

    def after_render(self) -> None:
        """Render path, after the scene placed the bodies at this frame's offset."""

    def on_env_switch(self) -> None:
        """The followed env changed (``scene.env_idx`` is already the new one)."""

    def on_reset(self) -> None:
        """The viewer reset the environment."""

    def cleanup(self) -> None:
        """Release GUI and scene handles."""
