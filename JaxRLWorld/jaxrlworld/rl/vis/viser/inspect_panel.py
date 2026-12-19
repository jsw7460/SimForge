"""The "Inspect" tab: live link/joint readout and a foot-height reference plane."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import trimesh
import trimesh.visual
import viser

from .panel import ViserPanel

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .scene import ViserScene

_FOOT_CANDIDATES = (
    "left_foot_link",
    "right_foot_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_foot",
    "right_foot",
)


def _wrap(inner: str) -> str:
    return (
        '<div style="font-size:0.8em;line-height:1.3;padding:0 1em .5em 1em;font-family:monospace;">' + inner + "</div>"
    )


class InspectPanel(ViserPanel):
    """Per-frame readout of foot height / link positions / joint angles.

    All values are read from the SAME accessors the rewards use
    (``robot_data.body_pos_w_by_ids`` / ``joint_pos``), so the foot z
    shown here is exactly the height the ``feet_clearance`` /
    ``feet_swing_height`` rewards optimise against. A movable horizontal
    plate marks a reference height.
    """

    def __init__(self, server: viser.ViserServer, env: World, scene: ViserScene):
        self._server = server
        self._env = env
        self._scene = scene
        self._foot_peak: dict[int, float] = {}
        self._foot_ids: dict[str, int] | None = None  # resolved lazily
        self._html: viser.GuiHtmlHandle | None = None
        self._ref_plane: Any = None

    def build(self, tabs: Any) -> None:
        with tabs.add_tab("Inspect", icon=viser.Icon.RULER_2):
            with self._server.gui.add_folder("Readout"):
                self._mode = self._server.gui.add_dropdown(
                    "Show",
                    options=["Off", "Foot height", "Link positions", "Joint angles"],
                    initial_value="Foot height",
                )
                self._html = self._server.gui.add_html("")
                reset_peak = self._server.gui.add_button("Reset foot peak")
                reset_peak.on_click(lambda _: self._foot_peak.clear())
            with self._server.gui.add_folder("Height reference"):
                self._ref_show = self._server.gui.add_checkbox("Show plane", initial_value=False)
                self._ref_height = self._server.gui.add_slider(
                    # Up to 1.2 m: tall enough to lay the plane through a
                    # tabletop (0.6) or a lift goal band (0.72-0.88), not
                    # just foot-swing heights.
                    "Height (m)",
                    min=0.0,
                    max=1.20,
                    step=0.005,
                    initial_value=0.11,
                )
                self._ref_show.on_update(lambda _: self._sync_ref_plane())
                self._ref_height.on_update(lambda _: self._sync_ref_plane())

        # A thin translucent plate at world z = slider; foot mesh renders above
        # it iff its world z clears the slider height (Z is unshifted by the
        # scene-follow offset, so render z == world z).
        plate = trimesh.creation.box(extents=(3.0, 3.0, 0.004))
        plate.visual = trimesh.visual.ColorVisuals(plate, face_colors=[80, 180, 255, 110])
        self._ref_plane = self._server.scene.add_mesh_trimesh(name="/height_ref", mesh=plate)
        self._ref_plane.position = (0.0, 0.0, float(self._ref_height.value))
        self._ref_plane.visible = False

    def _sync_ref_plane(self) -> None:
        self._ref_plane.position = (0.0, 0.0, float(self._ref_height.value))
        self._ref_plane.visible = bool(self._ref_show.value)

    def _resolve_foot_ids(self, rd: Any) -> dict[str, int]:
        bodies = set(self._env.scene_manager.find_body_names([".*"]))
        return {name: int(rd.find_body_index(name)) for name in _FOOT_CANDIDATES if name in bodies}

    def on_status(self) -> None:
        html = self._html
        if html is None:
            return
        mode = self._mode.value
        if mode == "Off":
            html.content = ""
            return

        env_idx = int(self._scene.env_idx)
        rd = self._env.get_robot_data("robot")

        if mode == "Foot height":
            if self._foot_ids is None:
                self._foot_ids = self._resolve_foot_ids(rd)
            if not self._foot_ids:
                html.content = _wrap("<i>no foot bodies found on this robot</i>")
                return
            rows = []
            for name, bid in self._foot_ids.items():
                ids_t = torch.tensor([bid], device=self._env.device)
                z = float(rd.body_pos_w_by_ids(ids_t)[env_idx, 0, 2])
                peak = max(self._foot_peak.get(bid, z), z)
                self._foot_peak[bid] = peak
                rows.append(f"{name:22s} z={z:6.3f}  peak={peak:6.3f}")
            note = "<span style='color:#888'>link-origin z (== reward height); sole ≈ z − 0.038</span>"
            html.content = _wrap("<br/>".join(rows) + "<br/>" + note)

        elif mode == "Link positions":
            pos = rd.body_pos_w_all[env_idx].detach().cpu().numpy()  # (num_bodies, 3)
            rows = [f"body {i:2d}  x={p[0]:6.3f} y={p[1]:6.3f} z={p[2]:6.3f}" for i, p in enumerate(pos)]
            html.content = _wrap("<br/>".join(rows))

        elif mode == "Joint angles":
            names = list(self._env.act_manager.actuated_joint_names)
            q = rd.joint_pos[env_idx].detach().cpu().numpy()
            rows = [f"{n:22s} {float(v):+.3f}" for n, v in zip(names, q)]
            html.content = _wrap("<br/>".join(rows))
