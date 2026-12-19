"""The "Dynamics" tab: turn the plant's physics while the policy runs.

One slider per :class:`DynamicsKnobTerm` the env registered (see
``configs/events/dynamics_knobs.py``). Moving a slider runs that manual
event term with the slider value, on the followed env or on every env,
through the unified DR term, so it reaches Genesis, Newton and MuJoCo
alike. The tab is absent when the env has no knobs.

Threads: slider callbacks only record the request; the write happens in
``before_step``, on the loop that steps the simulator.
"""

from __future__ import annotations

import traceback
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import viser

from jaxrlworld.rl.configs.events.dynamics_knobs import DynamicsKnobTerm

from .panel import ViserPanel

if TYPE_CHECKING:
    from jaxrlworld.rl.envs.world import World

    from .scene import ViserScene


class DynamicsPanel(ViserPanel):
    """Sliders over the env's manual DR knobs, with what each env got."""

    def __init__(self, server: viser.ViserServer, env: World, scene: ViserScene):
        self._server = server
        self._env = env
        self._scene = scene
        self._knobs: dict[str, DynamicsKnobTerm] = {
            name: term for name, term in env.event_manager.terms_in_mode("manual") if isinstance(term, DynamicsKnobTerm)
        }
        # What each env was last given, per knob: the readout, and what the
        # sliders show when the followed env changes.
        self._applied: dict[str, np.ndarray] = {
            name: np.full(env.num_envs, knob.nominal, dtype=np.float64) for name, knob in self._knobs.items()
        }
        self._sliders: dict[str, Any] = {}
        self._pending: dict[str, float] = {}
        self._failed: dict[str, str] = {}
        # Set while the panel itself moves the sliders (env switch, reset),
        # so those moves are not taken as requests.
        self._syncing = False
        self._all_envs: Any = None
        self._readout: Any = None

    def build(self, tabs: Any) -> None:
        if not self._knobs:
            return
        with tabs.add_tab("Dynamics", icon=viser.Icon.ADJUSTMENTS):
            self._all_envs = self._server.gui.add_checkbox(
                "Apply to all envs",
                initial_value=True,
                hint="Off: a slider changes only the env the camera follows.",
            )
            for name, knob in self._knobs.items():
                slider = self._server.gui.add_slider(
                    knob.label, min=knob.low, max=knob.high, step=knob.step, initial_value=knob.nominal
                )
                slider.on_update(lambda event, name=name: self._request(name, float(event.target.value)))
                self._sliders[name] = slider
            reset = self._server.gui.add_button("Reset to nominal")
            reset.on_click(lambda _: self._request_nominal())
            self._readout = self._server.gui.add_html("")
        self._refresh_readout()

    # ── UI thread ──────────────────────────────────────────────────

    def _request(self, name: str, value: float) -> None:
        if self._syncing:
            return
        self._pending[name] = value
        self._scene.needs_update = True

    def _request_nominal(self) -> None:
        for name, knob in self._knobs.items():
            self._pending[name] = knob.nominal
        self._set_sliders({name: knob.nominal for name, knob in self._knobs.items()})

    def _set_sliders(self, values: dict[str, float]) -> None:
        self._syncing = True
        for name, value in values.items():
            self._sliders[name].value = value
        self._syncing = False

    # ── Simulator loop ─────────────────────────────────────────────

    def before_step(self) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, {}
        if self._all_envs.value:
            env_ids = torch.arange(self._env.num_envs, device=self._env.device)
        else:
            env_ids = torch.tensor([int(self._scene.env_idx)], device=self._env.device)
        rows = env_ids.cpu().numpy()
        for name, value in pending.items():
            if name in self._failed:
                continue
            knob = self._knobs[name]
            params = {knob.range_param: (value, value)}
            if knob.coupled is not None:
                param, other = knob.coupled
                other_value = float(self._sliders[other].value)
                params[param] = (other_value, other_value)
            try:
                self._env.event_manager.run_term(name, env_ids, **params)
            except Exception:  # except-ok: the knob's error goes to the console and the panel; the viewer keeps running
                self._failed[name] = traceback.format_exc().strip().splitlines()[-1]
                print(f"[Dynamics] {knob.label} failed:\n{traceback.format_exc()}")
                self._sliders[name].disabled = True
                continue
            self._applied[name][rows] = value
            if knob.coupled is not None:
                self._applied[knob.coupled[1]][rows] = other_value
        self._refresh_readout()

    def on_env_switch(self) -> None:
        idx = int(self._scene.env_idx)
        self._set_sliders({name: float(values[idx]) for name, values in self._applied.items()})
        self._refresh_readout()

    def _refresh_readout(self) -> None:
        if self._readout is None:
            return
        idx = int(self._scene.env_idx)
        rows = [f"{self._knobs[name].label:<12} {values[idx]:.2f}" for name, values in self._applied.items()]
        rows += [
            f"<span style='color:#e74c3c'>{self._knobs[name].label} off: {err}</span>"
            for name, err in self._failed.items()
        ]
        self._readout.content = (
            '<div style="font-size:0.8em;line-height:1.3;padding:0 1em .5em 1em;font-family:monospace;">'
            f"<b>env {idx}</b><br/>" + "<br/>".join(rows) + "</div>"
        )
