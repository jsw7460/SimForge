from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco_warp
import torch
import warp as wp

from jaxrlworld.rl.envs.managers.common.contact import BaseContactManager, ContactGroup, primary_patterns
from jaxrlworld.rl.envs.managers.newton.contact_sensor import NewtonContactSensor
from jaxrlworld.rl.utils.pretty import create_manager_table, table_to_string

if TYPE_CHECKING:
    from jaxrlworld.rl.envs import World


class NewtonContactManager(BaseContactManager):
    """Named-group contact manager for Newton environments.

    Each :class:`jaxrlworld.rl.configs.sensors.ContactSensorCfg` becomes a
    named group, backed by :class:`NewtonContactSensor` (which wraps a
    native ``newton.sensors.SensorContact`` and adds substep history).
    Those wrappers are built post scene-build by ``NewtonSceneManager``
    and stored in ``scene_manager.sensors`` keyed by ``cfg.name``; here
    we just adopt them.
    """

    def __init__(self, env: World):
        super().__init__(env, compile_timing=env.env_cfg.compile_contact_kernels)
        # group name -> NewtonContactSensor
        self._group_sensors: dict[str, NewtonContactSensor] = {}
        # Per-step force memoization, keyed by ``env._cache_generation``
        # (bumped every physics substep and after resets/events, so a
        # cached read can never outlive the sensor state it came from).
        # ``is_contact`` / ``contact_force`` re-read the same group from
        # several reward/termination terms per step; each uncached read
        # costs a warp→torch crossing plus a reduction.
        self._force_cache: dict[str, tuple[int, torch.Tensor | None]] = {}
        # Lazily captured CUDA graph for the post-reset forward (see
        # refresh_after_reset); None until first capture or when the
        # scene manager runs without graphs.
        self._refresh_graph = None

    # -- sensor registration --

    def register_sensors(self) -> None:
        """Discover all contact sensors in the scene and register each as a group."""
        for sensor_name, sensor in self.env.scene_manager.sensors.items():
            if not isinstance(sensor, NewtonContactSensor):
                continue
            # ContactSensorCfg path — tracking names already resolved
            # (world-0 leaf names, in the native sensor's model order) by
            # the wrapper; the base class puts them in declared order.
            self._group_sensors[sensor_name] = sensor
            self._register_group(
                sensor_name,
                list(sensor.tracked_names),
                tuple(sensor.cfg.fields),
                patterns=primary_patterns(sensor.cfg, sensor.tracked_names),
            )

    # -- abstract impl --

    def _compute_group_contact_force(self, group: ContactGroup) -> torch.Tensor | None:
        gen = self.env._cache_generation
        hit = self._force_cache.get(group.name)
        if hit is not None and hit[0] == gen:
            return hit[1]
        value = self._group_sensors[group.name].compute_force()
        self._force_cache[group.name] = (gen, value)
        return value

    def _compute_group_contact_force_history(self, group: ContactGroup) -> torch.Tensor | None:
        return self._group_sensors[group.name].compute_history()  # (num_envs, N, H, 3) or None

    # -- per-env reset --

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        for sensor in self._group_sensors.values():
            sensor.reset(env_ids)

    def refresh_after_reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Recompute contacts for the freshly reset poses (MuJoCo semantics).

        Syncs the reset Newton state into the mjwarp buffers and runs a
        forward pass — the full MuJoCo pipeline up to constraint forces
        with no integration — so post-reset sensor reads carry the NEW
        pose's contacts and forces, exactly like mjlab's reset path.

        The forward and the native sensor refresh cover every env (the
        others recompute from an unchanged state); the history rings are
        written for the reset envs only, since every other env's newest
        frame is this substep's already.
        """
        if not self._group_sensors:
            return
        sm = self.env.scene_manager
        solver = sm.solver
        if not sm._use_mujoco_contacts:
            raise NotImplementedError(
                "refresh_after_reset only supports the use_mujoco_contacts=True "
                "path; the Newton-native contact pipeline injects externally "
                "collided contacts that a lone mjwarp forward would not reproduce."
            )
        # The eager sync + forward launches hundreds of kernels from the
        # host every reset (~15 ms/step under training reset churn), so
        # capture them into a CUDA graph once and replay it — the mjwarp
        # buffers and the state_0 reference are stable across steps, and
        # the scene manager captures its step graph the same way.
        with wp.ScopedDevice(sm.model.device):
            if sm.use_cuda_graph and self._refresh_graph is None:
                with wp.ScopedCapture() as capture:
                    self._forward_and_export_contacts()
                self._refresh_graph = capture.graph
            if self._refresh_graph is not None:
                wp.capture_launch(self._refresh_graph)
            else:
                self._forward_and_export_contacts()
        # Eager path: native sensor kernels, then the reset envs' newest
        # history frame — this is a reset, not the captured step.
        sm._update_sensors_native()
        if env_ids is None:
            env_ids = torch.arange(self.env.num_envs, device=self.env.device)
        for sensor in self._group_sensors.values():
            sensor.overwrite_latest(env_ids)
        # The per-step force memo may hold a read from before the reset.
        self.env._invalidate_cache()

    def _forward_and_export_contacts(self) -> None:
        """Forward the reset state in mjwarp and export its contact forces.

        ``solver.step`` is the only caller that writes the contact-force
        observable, so a lone forward leaves the sensors reading the
        previous step's forces; export them the way the step does.
        """
        sm = self.env.scene_manager
        solver = sm.solver
        solver._update_mjc_data(solver.mjw_data, sm.model, sm.state_0)
        mujoco_warp.forward(solver.mjw_model, solver.mjw_data)
        solver._populate_contact_observables(
            sm.observables.contacts,
            sm.observables.contact_f,
            preserve_geometry=not solver.mjw_model.opt.run_collision_detection,
        )

    # -- pretty print --

    def __str__(self) -> str:
        if not self._groups:
            return ""

        rows = []
        for gname, group in self._groups.items():
            for idx, name in enumerate(group.tracked_names):
                rows.append([gname, idx, name])

        table = create_manager_table(
            title="Contact Tracking (Newton)",
            columns=["Group", "Idx", "Name"],
            rows=rows,
            footer=f"{len(self._groups)} groups, {sum(g.num_tracked for g in self._groups.values())} tracked",
        )
        return table_to_string(table)
