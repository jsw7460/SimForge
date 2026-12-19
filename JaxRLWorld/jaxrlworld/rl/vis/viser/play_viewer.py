"""Interactive Viser play viewer with real-time pacing and simulation controls.

Concrete implementation of PlayViewerBase using Viser for 3D rendering
and GUI. It owns the step loop; everything shown besides the Controls
tab is the panel list it shares with the env's own viewer
(``viewer_panels.py``).
"""

from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor
from enum import Enum, auto
from threading import Lock
from typing import TYPE_CHECKING, Any

import viser

from .panel import ViserPanel
from .play_scene import BridgePlayScene
from .play_viewer_base import PlayViewerBase
from .viewer_panels import standard_panels

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World
    from jaxrlworld.rl.evals.policy_wrappers import PolicyWrapper

    from .scene import ViserScene


class _UpdateReason(Enum):
    ACTION = auto()
    ENV_SWITCH = auto()
    SCENE_REQUEST = auto()


class ViserPlayViewer(PlayViewerBase):
    """Interactive Viser-based viewer with playback controls."""

    def __init__(
        self,
        env: World,
        play_scene: BridgePlayScene,
        policy: PolicyWrapper,
        frame_rate: float = 60.0,
        port: int = 8080,
        share: bool = True,
    ) -> None:
        super().__init__(env, policy, frame_rate)
        self._play_scene = play_scene
        self._port = port
        self._share = share
        self._sim_lock = Lock()
        self._panels: list[ViserPanel] = []

    # ── Setup ──────────────────────────────────────────────────────

    def setup(self) -> None:
        self._server = viser.ViserServer(port=self._port, label="SimForge PlayViewer")
        if self._share:
            self._server.request_share_url()

        self._threadpool = ThreadPoolExecutor(max_workers=1)
        self._counter = 0
        self._pending_reasons: set[_UpdateReason] = set()

        # Build 3D scene (geometry, ground plane, etc.).
        self._scene: ViserScene = self._play_scene.create(self._server)
        self._scene.set_on_env_switch(self._on_env_switch)

        tabs = self._server.gui.add_tab_group()
        self._build_controls_tab(tabs)
        self._panels = standard_panels(self._server, self.env, self._scene, playback=self)
        for panel in self._panels:
            panel.build(tabs)

        self._update_status_display()
        print(f"[PlayViewer] Started on port {self._port}. Open the URL above to view. Press Play to start.")

    def _build_controls_tab(self, tabs: Any) -> None:
        with tabs.add_tab("Controls", icon=viser.Icon.SETTINGS):
            with self._server.gui.add_folder("Info"):
                self._status_html = self._server.gui.add_html("")

            with self._server.gui.add_folder("Simulation"):
                self._pause_button = self._server.gui.add_button(
                    "Play" if self._is_paused else "Pause",
                    icon=viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE,
                )
                self._pause_button.on_click(lambda _: self.request_toggle_pause())

                step_btn = self._server.gui.add_button("Step", icon=viser.Icon.PLAYER_TRACK_NEXT)
                step_btn.on_click(lambda _: self.request_single_step())

                reset_btn = self._server.gui.add_button("Reset Environment")
                reset_btn.on_click(lambda _: self.request_reset())

                speed_btns = self._server.gui.add_button_group("Speed", options=["Slower", "1x", "Faster"])

                @speed_btns.on_click
                def _(event) -> None:
                    v = event.target.value
                    if v == "Slower":
                        self.request_speed_down()
                    elif v == "1x":
                        self.request_reset_speed()
                    else:
                        self.request_speed_up()

    # ── Callbacks ──────────────────────────────────────────────────

    def _on_env_switch(self) -> None:
        self._pending_reasons.add(_UpdateReason.ENV_SWITCH)
        for panel in self._panels:
            panel.on_env_switch()

    def _process_actions(self) -> None:
        # Panels may write the simulator here (command override, physics
        # knobs), so the render worker must not be reading it.
        with self._sim_lock:
            for panel in self._panels:
                panel.before_step()
        had_actions = bool(self._actions)
        super()._process_actions()
        if had_actions:
            self._pending_reasons.add(_UpdateReason.ACTION)
            self._sync_ui_state()

    def _sync_ui_state(self) -> None:
        self._pause_button.label = "Play" if self._is_paused else "Pause"
        self._pause_button.icon = viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE
        self._update_status_display()

    def _execute_step(self) -> bool:
        """Step under ``_sim_lock``, the lock the scene update holds on its
        worker thread, so the update never reads the simulator mid-step
        (OvPhysX refuses tensor reads while a step runs: "TensorAPI read
        failed")."""
        with self._sim_lock:
            return super()._execute_step()

    def reset_environment(self) -> None:
        with self._sim_lock:
            super().reset_environment()
        for panel in self._panels:
            panel.on_reset()

    # ── Sync loop ──────────────────────────────────────────────────

    @staticmethod
    def _should_submit(counter: int, paused: bool, has_pending: bool) -> bool:
        """30Hz gating (every other 60Hz tick), skip when paused with no changes."""
        if counter % 2 != 0:
            return False
        return not paused or has_pending

    def sync_env_to_viewer(self) -> None:
        self._counter += 1

        if self._counter % 10 == 0:
            self._update_status_display()

        for panel in self._panels:
            panel.on_tick(paused=self._is_paused)

        has_pending = bool(self._pending_reasons) or self._scene.needs_update
        if self._scene.needs_update:
            self._pending_reasons.add(_UpdateReason.SCENE_REQUEST)

        if not self._should_submit(self._counter, self._is_paused, has_pending):
            return

        def _do_update() -> None:
            try:
                with self._sim_lock:
                    with self._server.atomic():
                        # Invalidate the bridge's per-frame cache so the
                        # scene and every panel share one batched fetch.
                        self._scene.begin_frame()
                        # Debug shapes are queued BEFORE update() so the same
                        # frame's _sync_debug_visuals (called inside update)
                        # picks them up — otherwise they lag by one frame.
                        for panel in self._panels:
                            panel.before_render()
                        self._scene.update()
                        for panel in self._panels:
                            panel.after_render()
                        self._server.flush()
            except Exception:  # except-ok: the render worker thread prints the full traceback and keeps serving frames
                print(f"[PlayViewer] Scene update error:\n{traceback.format_exc()}")

        self._threadpool.submit(_do_update)
        self._pending_reasons.clear()
        self._scene.needs_update = False

    def sync_viewer_to_env(self) -> None:
        pass

    # ── Lifecycle ──────────────────────────────────────────────────

    def close(self) -> None:
        for panel in self._panels:
            panel.cleanup()
        self._threadpool.shutdown(wait=True)
        self._server.stop()

    def is_running(self) -> bool:
        return True

    # ── Status display ─────────────────────────────────────────────

    def _update_status_display(self) -> None:
        s = self.get_status()
        rt = f"{s.actual_realtime:.2f}x" if s.actual_realtime > 0 else "\u2014"
        cap = ' <span style="color:#e74c3c;">[CAPPED]</span>' if s.capped else ""
        err = ""
        if s.last_error:
            line = s.last_error.strip().splitlines()[-1]
            err = f'<br/><span style="color:#e74c3c;"><strong>Error:</strong> {line}</span>'
        self._status_html.content = (
            '<div style="font-size:0.85em;line-height:1.25;padding:0 1em .5em 1em;">'
            f"<strong>Status:</strong> {'Paused' if s.paused else 'Running'}{cap}<br/>"
            f"<strong>Steps:</strong> {s.step_count}<br/>"
            f"<strong>Speed:</strong> {s.speed_label}<br/>"
            f"<strong>Target RT:</strong> {s.target_realtime:.2f}x<br/>"
            f"<strong>Actual RT:</strong> {rt} ({s.smoothed_fps:.0f} FPS){err}"
            "</div>"
        )
        for panel in self._panels:
            panel.on_status()
