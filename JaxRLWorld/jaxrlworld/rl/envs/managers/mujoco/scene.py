from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal

import mujoco
import torch

from jaxrlworld.rl.actuators.actuator_cfg import ImplicitActuatorCfg
from jaxrlworld.rl.configs.robots.kinematic_tree import KinematicTree
from jaxrlworld.rl.configs.scene.terrain_config import TerrainCfg
from jaxrlworld.rl.configs.scene.unified_entity_config import (
    EntityCfg,
    MujocoEntityCfg,
)
from jaxrlworld.rl.configs.sensors import ContactSensorCfg
from jaxrlworld.rl.configs.sensors.camera_sensor_config import CameraSensorCfg, resolve_mjcf_geom_groups
from jaxrlworld.rl.envs.indexing import ArticulationIndexing
from jaxrlworld.rl.envs.managers.base import BaseManager
from jaxrlworld.rl.envs.managers.common.canonical_joint_order import filter_canonical_to_actuated
from jaxrlworld.rl.envs.managers.common.scene_helpers import build_kinematic_trees
from jaxrlworld.rl.envs.managers.common.visual_mesh import extract_visual_meshes_from_mj_model
from jaxrlworld.rl.envs.managers.registry import ManagerRegistry
from jaxrlworld.rl.utils.resolve import resolve_callable

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.scene import Scene, SceneCfg
    from mjlab.sim import Simulation

    from jaxrlworld.rl.envs import World


def _canonical_joint_order_mujoco(mj_model, body_prefix: str | None = None) -> list[str]:
    """Canonical joint name list — DFS walk of the MjModel body tree with
    siblings sorted alphabetically by bare body name at each node, collecting
    each body's joints (sorted alphabetically when a body owns multiple) when
    visited.

    Returns bare joint names (entity prefix stripped); the world body (id 0)
    is skipped.

    ``body_prefix`` restricts the walk to one attached entity. mjlab attaches
    each entity under ``"{name}/"`` and this function reports bare names, so
    two entities built from the same model contribute the SAME joint names to
    an unrestricted walk — and a caller filtering by name then cannot tell
    which arm a joint belongs to, silently mapping both to the first one.
    """
    n = mj_model.nbody
    raw_body_names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(n)]

    def _bare(name: str) -> str:
        return name.rsplit("/", 1)[-1] if "/" in name else name

    if body_prefix is None:
        in_scope = [True] * n
    else:
        in_scope = [name.startswith(body_prefix) for name in raw_body_names]

    bare_body_names = [_bare(b) for b in raw_body_names]
    children: dict[int, list[int]] = {}
    roots: list[int] = []
    for i in range(n):
        if not in_scope[i]:
            continue
        p = int(mj_model.body_parentid[i])
        if p == i:  # world body: parent is itself (id 0).
            continue
        if in_scope[p] and p != 0:
            children.setdefault(p, []).append(i)
        else:
            # Parent is out of scope (or the world): this body is a root of
            # the scoped subtree.
            roots.append(i)
    for k in children:
        children[k].sort(key=lambda i: bare_body_names[i])
    roots.sort(key=lambda i: bare_body_names[i])

    out: list[str] = []
    stack = list(reversed(roots))
    while stack:
        i = stack.pop()
        adr = int(mj_model.body_jntadr[i])
        num = int(mj_model.body_jntnum[i])
        if num > 0:
            joint_pairs = []
            for j in range(adr, adr + num):
                jn = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                joint_pairs.append((j, _bare(jn)))
            joint_pairs.sort(key=lambda pair: pair[1])
            for _j_id, jn in joint_pairs:
                out.append(jn)
        kids = children.get(i, [])
        for kid in reversed(kids):
            stack.append(kid)
    return out


def _to_mjlab_sensor_cfg(cfg: Any, root_body_of: Callable[[str], str]) -> Any:
    """Convert a sim-agnostic ContactSensorCfg to mjlab's ContactSensorCfg.

    Other sensor-config types are returned unchanged (the mjlab scene
    only needs ContactSensorCfg conversion today). The ``mjlab`` import
    stays function-local: ``mujoco/scene.py`` imports mjlab lazily
    everywhere so the module loads without mjlab installed.

    Args:
        cfg: The sim-agnostic sensor config.
        root_body_of: Entity name -> its root body name, needed to express
            ``mode="entity"`` as a MuJoCo subtree reference.
    """
    if not isinstance(cfg, ContactSensorCfg):
        return cfg
    from mjlab.sensor import (  # local-import: backend (mjlab), only on the mujoco path
        ContactMatch as MjContactMatch,
        ContactSensorCfg as MjContactSensorCfg,
    )

    def _match(m):
        if m is None:
            return None
        if m.mode == "entity":
            # MuJoCo's contact sensor takes ONE reference object, so "any part
            # of X" cannot be a body list — it has to be a subtree. mjlab
            # resolves the pattern against the entity's bodies and, with the
            # "first" policy below, keeps its first one, which is always the
            # entity's root body; the subtree rooted there spans the entity.
            # mjlab passes a subtree pattern through VERBATIM as the sensor's
            # reference name, so it has to be the real root body, not a
            # wildcard.
            return MjContactMatch(mode="subtree", pattern=root_body_of(m.entity), entity=m.entity, exclude=m.exclude)
        return MjContactMatch(mode=m.mode, pattern=m.pattern, entity=m.entity, exclude=m.exclude)

    # A named secondary that expands to several elements has no MuJoCo
    # representation: one sensor, one reference. mjlab's default is to keep the
    # first match silently — which watches one jaw of a gripper and reports the
    # other as never touching. Make it raise instead; "entity" mode is the
    # supported way to mean "all of them", and its single subtree reference is
    # correct by construction rather than by truncation.
    entity_scoped = cfg.secondary is not None and cfg.secondary.mode == "entity"
    return MjContactSensorCfg(
        name=cfg.name,
        primary=_match(cfg.primary),
        secondary=_match(cfg.secondary),
        fields=cfg.fields,
        reduce=cfg.reduce,
        num_slots=cfg.num_slots,
        secondary_policy="first" if entity_scoped else "error",
        global_frame=cfg.global_frame,
        history_length=cfg.history_length,
    )


def _rigid_object_spec_fn(source_path: str, floating: bool):
    """Build a ``spec_fn`` for a passive rigid object from a URDF/MJCF file.

    Returns a zero-arg callable producing a fresh ``mujoco.MjSpec`` (the shape
    mjlab's ``EntityCfg.spec_fn`` expects). When ``floating`` is True a free
    joint is added to the single root body so the object is a 6-DOF floating
    base (box / ball / mug); when False the body stays welded to the world
    (table / wall).
    """

    def spec_fn():
        spec = mujoco.MjSpec.from_file(source_path)
        if floating:
            spec.worldbody.bodies[0].add_freejoint()
        return spec

    return spec_fn


def _spec_fn_without_self_collisions(spec_fn: Callable) -> Callable:
    """Wrap an entity ``spec_fn`` so no two bodies of that entity collide.

    mjlab has no self-collision switch: the model's own ``contype`` /
    ``conaffinity`` decide, and the arm assets leave every pair enabled.
    Newton reads ``EntityCfg.enable_self_collisions`` and Genesis has its
    scene-wide ``enable_self_collision``, so a preset that turned it off
    there still paid for, and felt, intra-entity contacts on this backend.
    A ``<contact><exclude>`` per body pair is MuJoCo's spelling of the same
    switch; ``MjSpec.attach`` prefixes the pair's body names with the rest.
    """

    def wrapped():
        spec = spec_fn()
        bodies = [body for body in spec.bodies if body.name != "world"]
        for i, body_a in enumerate(bodies):
            for body_b in bodies[i + 1 :]:
                spec.add_exclude(name=f"{body_a.name}-{body_b.name}", bodyname1=body_a.name, bodyname2=body_b.name)
        return spec

    return wrapped


@dataclass
class MujocoSceneManagerConfig:
    """Internal config consumed by MujocoSceneManager.

    Populated from MujocoSceneConfig by mjlab_env at build time.
    Users should not construct this directly — use MujocoSceneConfig
    in presets instead.
    """

    device: str = "cuda:0"
    robot_entity_name: str = "robot"
    num_envs: int = 4096
    env_spacing: float = 2.0
    physics_dt: float = 0.002
    substeps: int = 1

    # Entities — unified EntityCfg dict (auto-converted to mjlab)
    entities: dict[str, EntityCfg] | None = None

    # Passive rigid objects (no actuated joints) — graspable objects, props,
    # static fixtures. Added to the same mjlab Scene.entities registry but
    # tracked separately so the env reads them via RigidObjectData (root-only),
    # mirroring IsaacLab's scene.articulations vs scene.rigid_objects split.
    rigid_objects: dict[str, EntityCfg] = field(default_factory=dict)

    # Sensors — sim-agnostic jaxrlworld.rl.configs.sensors.ContactSensorCfg
    # objects, converted to mjlab sensor configs in
    # MujocoSceneManager.build_scene.
    sensors: tuple[ContactSensorCfg, ...] = ()

    # Cameras — sim-agnostic jaxrlworld.rl.configs.sensors.CameraSensorCfg
    # objects, kept apart from ``sensors`` so the same field name means
    # the same thing on every backend.
    cameras: tuple[CameraSensorCfg, ...] = ()

    # Terrain (flat plane by default; generator → injected heightfield).
    terrain_cfg: TerrainCfg = field(default_factory=lambda: TerrainCfg(terrain_type="plane"))

    # Edits to the whole scene spec before compile (``MujocoSceneConfig``).
    scene_spec_fn: Any = None

    # Solver. Copied field-for-field from ``MujocoSceneConfig`` by
    # ``MjlabEnv``; the four cross-backend fields have no default there
    # (``MujocoSceneConfig.require_solver_fields``) and none here, so this
    # class cannot reintroduce a physics default of its own.
    solver_iterations: int | None = None
    solver_ls_iterations: int | None = None
    ccd_iterations: int = 50
    nconmax: int | None = 35
    njmax: int | None = 1500
    impratio: float | None = None
    cone: Literal["pyramidal", "elliptic"] | None = None
    contact_sensor_maxmatch: int = 64
    # MuJoCo option disable bits; see ``MujocoSceneConfig.disableflags``.
    disableflags: tuple[str, ...] = ()
    # MuJoCo Warp's in-kernel overflow / solver-budget warning print; see
    # ``MujocoSceneConfig.warn_overflow``.
    warn_overflow: bool = False


class MujocoSceneManager(BaseManager):
    """Manages mjlab Scene and Simulation lifecycle.

    This manager wraps mjlab's Scene and Simulation classes to provide
    a jaxrlworld-compatible interface for MuJoCo-based environments.

    The scene is built in the following order:
    1. Create Scene from SceneCfg (builds MjSpec)
    2. Compile Scene to get MjModel
    3. Create Simulation with MjModel
    4. Initialize Scene with Simulation data

    Example:
        scene_manager = MujocoSceneManager(env, config)
        scene_manager.build_scene()

        # In simulation loop:
        scene_manager.step()
    """

    def __init__(self, env: World, config: MujocoSceneManagerConfig):
        super().__init__(env)
        self.config = config

        # mjlab objects (initialized in build_scene)
        self._mjlab_scene_cfg: SceneCfg = None
        self._scene: Scene = None
        self._sim: Simulation = None

        # Names of passive rigid objects (subset of the mjlab Scene.entities
        # registry). The ``entities`` / ``rigid_objects`` properties partition
        # the single mjlab registry by this list.
        self._rigid_object_names: list[str] = []
        self._entity_root_body_cache: dict[str, str] = {}

        # Kinematic trees for each entity
        self.trees: dict[str, KinematicTree] = {}

        # Timing
        self._physics_dt: float | None = None  # updated from sim config

        # Terrain importer (owns terrain data + per-env origins / curriculum).
        self.terrain = ManagerRegistry.create(
            "mujoco",
            "terrain",
            cfg=self.config.terrain_cfg,
            num_envs=self.config.num_envs,
            device=self.config.device,
        )

    @property
    def scene(self) -> Scene:
        """The mjlab Scene instance."""
        return self._scene

    @property
    def sim(self) -> Simulation:
        """The mjlab Simulation instance."""
        return self._sim

    @property
    def model(self):
        """The mujoco-warp Model."""
        if self._sim is None:
            return None
        return self._sim.model

    @property
    def data(self):
        """The mujoco-warp Data, through mjlab's torch bridge."""
        if self._sim is None:
            return None
        return self._sim.data

    @property
    def wp_data(self):
        """The mujoco-warp Data itself, warp arrays and all."""
        if self._sim is None:
            return None
        return self._sim.wp_data

    @property
    def mj_model(self):
        """The MuJoCo MjModel."""
        if self._sim is None:
            return None
        return self._sim.mj_model

    def get_visual_meshes(self, body_names: tuple[str, ...]):
        """Per-body visual ``trimesh.Trimesh`` in body-local frame for the
        viser ghost overlay (and any other consumer needing static visual
        geometry). mjlab path: ``Scene.compile()`` returns a fresh single-
        robot ``MjModel`` reflecting any per-env ``spec_fn`` rewrites; we
        hand it to the shared MjModel-based extractor."""
        return extract_visual_meshes_from_mj_model(self._scene.compile(), body_names)

    @property
    def physics_dt(self) -> float:
        """Physics timestep."""
        return self._physics_dt

    @property
    def robot(self) -> Entity:
        """Get the main robot entity."""
        return self._scene[self.config.robot_entity_name]

    @property
    def entities(self) -> dict[str, Entity]:
        """Articulated entities (robots).

        mjlab keeps a single ``Scene.entities`` registry for every body; we
        partition it by name so the env routes articulations to RobotData and
        passive rigid objects to RigidObjectData (mirrors IsaacLab's
        scene.articulations vs scene.rigid_objects).
        """
        return {n: e for n, e in self._scene.entities.items() if n not in self._rigid_object_names}

    @property
    def rigid_objects(self) -> dict[str, Entity]:
        """Passive rigid objects (no actuated joints)."""
        return {n: self._scene.entities[n] for n in self._rigid_object_names}

    def _to_mjlab_camera_cfg(self, cfg: CameraSensorCfg) -> Any:
        """Convert a sim-agnostic CameraSensorCfg to mjlab's.

        mjlab is the one backend that can ride an MJCF ``<camera>``
        element directly, so ``camera_name`` is passed through and the
        asset keeps defining the placement and the intrinsics. The
        by-hand path is expressed as a parented camera instead.
        """
        from mjlab.sensor import (
            CameraSensorCfg as MjCameraSensorCfg,  # local-import: backend (mjlab), only on the mujoco path
        )

        entity = cfg.entity_name
        entity_cfg = self.config.entities[entity]
        if cfg.enabled_geom_groups is not None:
            geom_groups = tuple(cfg.enabled_geom_groups)
        else:
            # Group 0 is MuJoCo's default, and it is where every geom that
            # came from somewhere other than this entity's MJCF ends up —
            # the table and the cubes are URDFs. Dropping it would leave
            # the camera staring at a robot in an empty world.
            geom_groups = (0,) + resolve_mjcf_geom_groups(entity_cfg.mjcf_path, cfg.visible_geometry)
        shared = dict(
            name=cfg.name,
            width=cfg.width,
            height=cfg.height,
            data_types=tuple(cfg.data_types),
            enabled_geom_groups=geom_groups,
        )
        if cfg.camera_name is not None:
            return MjCameraSensorCfg(
                camera_name=f"{entity}/{cfg.camera_name}",
                # None keeps whatever the asset declares — on the YAM arm
                # that is a sensor size and focal length, not an fovy.
                fovy=cfg.fovy,
                **shared,
            )
        return MjCameraSensorCfg(
            parent_body=f"{entity}/{cfg.link_name}",
            pos=tuple(cfg.offset.pos),
            quat=tuple(cfg.offset.quat),
            fovy=cfg.fovy,
            **shared,
        )

    @property
    def camera_sensors(self) -> dict[str, Any]:
        """The sim-agnostic cameras, by name.

        mjlab keeps cameras in the same registry as every other sensor;
        this picks out the ones a CameraSensorCfg asked for, so an
        observation term reaches them the same way on every backend.
        """
        return {cfg.name: self.sensors[cfg.name] for cfg in self.config.cameras}

    @property
    def sensors(self) -> dict[str, Any]:
        """Get all sensors."""
        return self._scene.sensors

    @property
    def env_origins(self) -> torch.Tensor:
        """Per-env world-frame spawn offsets ``(num_envs, 3)``.

        Generator terrain: comes from the ``TerrainImporter`` sub-terrain
        grid. Plane terrain: comes from mjlab's ``Scene.env_origins``
        (its ``env_spacing`` grid), so we keep mjlab's native multi-env
        layout for flat scenes.
        """
        if self.terrain.data is not None:
            return self.terrain.env_origins
        return self._scene.env_origins

    def build_scene(self) -> None:
        """Build the scene and simulation from config.

        Constructs mjlab SceneCfg and SimulationCfg internally from the
        jaxrlworld config fields.  No mjlab imports needed at config level.
        """
        from mjlab.scene import (  # local-import: backend (mjlab), only on the mujoco path
            Scene,
            SceneCfg,
        )
        from mjlab.sim import (  # local-import: backend (mjlab), only on the mujoco path
            MujocoCfg,
            Simulation,
            SimulationCfg,
        )
        from mjlab.terrains import TerrainEntityCfg  # local-import: backend (mjlab), only on the mujoco path

        # Terrain importer (constructed in __init__) decides between
        # mjlab's built-in plane and a spec_fn that injects our generated
        # heightfield in a "terrain" body. ``self.terrain.data`` is then
        # available for the out-of-bounds termination + viser bridge.
        terrain_spec_fn = self.terrain.build_spec_fn()
        spec_fns = [fn for fn in (terrain_spec_fn, self.config.scene_spec_fn) if fn is not None]

        def scene_spec_fn(spec) -> None:
            for fn in spec_fns:
                fn(spec)

        # Build mjlab SceneCfg
        scene_cfg = SceneCfg(
            num_envs=self.config.num_envs,
            env_spacing=self.config.env_spacing,
            terrain=None if terrain_spec_fn is not None else TerrainEntityCfg(terrain_type="plane"),
            entities={},
            sensors=(),
            spec_fn=scene_spec_fn if spec_fns else None,
        )
        self._mjlab_scene_cfg = scene_cfg

        # Convert unified entities → mjlab entities and merge
        if self.config.entities is not None:
            self._build_mjlab_entities()

        # Convert passive rigid objects → actuator-free mjlab entities.
        self._build_mjlab_rigid_objects()

        # Sensors last: a ``mode="entity"`` match needs the entity's root body
        # name, which only its (now registered) mjlab spec knows.
        scene_cfg.sensors = tuple(
            _to_mjlab_sensor_cfg(s, self._mjlab_entity_root_body) for s in self.config.sensors
        ) + tuple(self._to_mjlab_camera_cfg(c) for c in self.config.cameras)

        # Create scene
        self._scene = Scene(scene_cfg, device=self.config.device)

        # Compile to get MjModel
        mj_model = self._scene.compile()

        # Build SimulationCfg
        substep_dt = self.config.physics_dt / self.config.substeps
        sim_cfg = SimulationCfg(
            nconmax=self.config.nconmax,
            njmax=self.config.njmax,
            mujoco=MujocoCfg(
                timestep=substep_dt,
                iterations=self.config.solver_iterations,
                ls_iterations=self.config.solver_ls_iterations,
                ccd_iterations=self.config.ccd_iterations,
                impratio=self.config.impratio,
                cone=self.config.cone,
                disableflags=self.config.disableflags,
            ),
            contact_sensor_maxmatch=self.config.contact_sensor_maxmatch,
            warn_overflow=self.config.warn_overflow,
        )

        # Update physics dt (the per-substep dt used by MuJoCo internally)
        self._physics_dt = sim_cfg.mujoco.timestep

        # Create simulation
        self._sim = Simulation(
            num_envs=self._scene.num_envs,
            cfg=sim_cfg,
            model=mj_model,
            device=self.config.device,
        )

        # Initialize scene with simulation data
        self._scene.initialize(
            mj_model=self._sim.mj_model,
            model=self._sim.model,
            data=self._sim.data,
        )

        # Drop every sensor's cached read whenever step/forward/reset changes
        # the sim data, as mjlab's own ManagerBasedRlEnv registers. Without it
        # a sensor read after ``forward()`` returns the value cached before it.
        self._sim.add_data_listener(self._scene.invalidate_sensor_caches)

        # Hand the scene's sensor context to the simulation, as mjlab's own
        # ManagerBasedRlEnv does right after initialize(). ``Scene.initialize``
        # builds one only when some sensor declares it needs rendering, and
        # ``Simulation.sense`` returns immediately without it — so a camera
        # registered but never wired renders nothing and reports a depth
        # buffer of zeros, with the right shape and dtype, on every step.
        if self._scene.sensor_context is not None:
            self._sim.set_sensor_context(self._scene.sensor_context)

        # Build kinematic trees for each entity
        self._set_kinematic_tree()

    def _build_mjlab_entities(self) -> None:
        """Convert unified entities to mjlab EntityCfg and merge into SceneCfg.

        Actuator type mapping (automatic):
          ImplicitActuatorCfg → BuiltinPositionActuatorCfg (simulator PD)
          Any other type      → BuiltinMotorActuatorCfg (direct torque)
        """
        from mjlab.actuator.builtin_actuator import (  # local-import: backend (mjlab), only on the mujoco path
            BuiltinMotorActuatorCfg,
            BuiltinPositionActuatorCfg,
        )
        from mjlab.entity import (  # local-import: backend (mjlab), only on the mujoco path
            EntityArticulationInfoCfg,
            EntityCfg as MjlabEntityCfg,
        )

        for entity_name, cfg in self.config.entities.items():
            if not isinstance(cfg, MujocoEntityCfg):
                raise ValueError(f"MuJoCo entity '{entity_name}' must be MujocoEntityCfg, got {type(cfg).__name__}")
            if cfg.spec_fn is None:
                raise ValueError(f"MuJoCo entity '{entity_name}' requires 'spec_fn'")

            # Convert actuator configs → mjlab actuator configs.
            # When stiffness/damping/armature/effort_limit are dicts, we expand
            # into one mjlab actuator per regex key so each gets the correct
            # per-pattern value. mjlab's Builtin*ActuatorCfg only accepts scalar
            # effort_limit, so dict expansion here is mandatory.
            def _pick(value, pattern, fallback):
                """Resolve scalar-or-dict to a single scalar for one pattern."""
                if isinstance(value, dict):
                    return value.get(pattern, fallback)
                if isinstance(value, int | float):
                    return value
                return fallback

            mjlab_actuators = []
            for act_cfg in cfg.articulation.actuators:
                if isinstance(act_cfg, ImplicitActuatorCfg):
                    if isinstance(act_cfg.stiffness, dict):
                        # Expand: one BuiltinPositionActuator per gain key
                        for pattern in act_cfg.stiffness.keys():
                            mjlab_actuators.append(
                                BuiltinPositionActuatorCfg(
                                    target_names_expr=(pattern,),
                                    stiffness=_pick(act_cfg.stiffness, pattern, 0.0),
                                    damping=_pick(act_cfg.damping, pattern, 0.0),
                                    effort_limit=_pick(act_cfg.effort_limit, pattern, None),
                                    armature=_pick(act_cfg.armature, pattern, 0.0),
                                    frictionloss=act_cfg.frictionloss,
                                )
                            )
                    else:
                        stiffness = act_cfg.stiffness if isinstance(act_cfg.stiffness, int | float) else 0.0
                        damping = act_cfg.damping if isinstance(act_cfg.damping, int | float) else 0.0
                        armature = act_cfg.armature if isinstance(act_cfg.armature, int | float) else 0.0
                        effort_limit = act_cfg.effort_limit if isinstance(act_cfg.effort_limit, int | float) else None
                        mjlab_actuators.append(
                            BuiltinPositionActuatorCfg(
                                target_names_expr=act_cfg.target_names_expr,
                                stiffness=stiffness,
                                damping=damping,
                                effort_limit=effort_limit,
                                armature=armature,
                                frictionloss=act_cfg.frictionloss,
                            )
                        )
                else:
                    # Explicit actuator (IdealPD, LSTM, etc.) → motor mode
                    if isinstance(act_cfg.armature, dict):
                        # Expand: one BuiltinMotorActuator per armature key
                        for pattern, arm in act_cfg.armature.items():
                            mjlab_actuators.append(
                                BuiltinMotorActuatorCfg(
                                    target_names_expr=(pattern,),
                                    effort_limit=_pick(act_cfg.effort_limit, pattern, 1000.0),
                                    armature=arm,
                                    frictionloss=act_cfg.frictionloss,
                                )
                            )
                    else:
                        armature = act_cfg.armature if isinstance(act_cfg.armature, int | float) else 0.0
                        effort_limit = act_cfg.effort_limit if isinstance(act_cfg.effort_limit, int | float) else 1000.0
                        mjlab_actuators.append(
                            BuiltinMotorActuatorCfg(
                                target_names_expr=act_cfg.target_names_expr,
                                effort_limit=effort_limit,
                                armature=armature,
                                frictionloss=act_cfg.frictionloss,
                            )
                        )

            articulation_info = (
                EntityArticulationInfoCfg(
                    actuators=tuple(mjlab_actuators),
                    soft_joint_pos_limit_factor=cfg.articulation.soft_joint_pos_limit_factor,
                )
                if mjlab_actuators
                else None
            )

            # Build mjlab EntityCfg
            init_state = MjlabEntityCfg.InitialStateCfg(
                pos=cfg.init_state.pos,
                rot=cfg.init_state.rot,
                joint_pos=cfg.init_state.joint_pos or None,
                joint_vel=cfg.init_state.joint_vel,
            )
            spec_fn = cfg.spec_fn
            if isinstance(spec_fn, str):
                spec_fn = resolve_callable(spec_fn)
            if not cfg.enable_self_collisions:
                spec_fn = _spec_fn_without_self_collisions(spec_fn)
            mjlab_cfg = MjlabEntityCfg(
                init_state=init_state,
                spec_fn=spec_fn,
                articulation=articulation_info,
                collisions=cfg.collisions,
                sort_actuators=True,
            )

            self._mjlab_scene_cfg.entities[entity_name] = mjlab_cfg

    def _build_mjlab_rigid_objects(self) -> None:
        """Convert passive ``RigidObjectCfg`` entries → actuator-free mjlab entities.

        A rigid object is a single-body system with no actuated joints, loaded
        from its URDF/MJCF source (``mjcf_path`` preferred over ``urdf_path``).
        It is added to the same mjlab ``SceneCfg.entities`` registry as
        articulations (mjlab has one entity registry) but its name is recorded
        in ``self._rigid_object_names`` so the ``entities`` / ``rigid_objects``
        properties partition the registry and the env routes it to a
        RigidObjectData (root-only) reader.
        """
        from mjlab.entity import EntityCfg as MjlabEntityCfg  # local-import: backend (mjlab), only on the mujoco path

        for object_name, cfg in self.config.rigid_objects.items():
            source_path = cfg.mjcf_path or cfg.urdf_path
            if source_path is None:
                raise ValueError(f"Rigid object '{object_name}' requires 'mjcf_path' or 'urdf_path'")

            init_state = MjlabEntityCfg.InitialStateCfg(
                pos=cfg.init_state.pos,
                rot=cfg.init_state.rot,
            )
            mjlab_cfg = MjlabEntityCfg(
                init_state=init_state,
                spec_fn=_rigid_object_spec_fn(source_path, cfg.floating),
                articulation=None,
                sort_actuators=True,
            )
            self._mjlab_scene_cfg.entities[object_name] = mjlab_cfg
            self._rigid_object_names.append(object_name)

    def _mjlab_entity_root_body(self, entity_name: str) -> str:
        """Root body name of a registered mjlab entity.

        Built from the entity's own spec (``spec.bodies[1]`` — index 0 is the
        worldbody), which is what mjlab's ``Entity.root_body`` reads. The spec
        is the pre-attach one, so for a fixed-base entity this is the real root
        rather than the ``mocap_base`` wrapper mjlab adds above it; a subtree
        rooted there still spans every body that can carry contact geometry.
        Cached because building a spec parses the asset.
        """
        cached = self._entity_root_body_cache.get(entity_name)
        if cached is not None:
            return cached
        entities = self._mjlab_scene_cfg.entities
        if entity_name not in entities:
            raise ValueError(
                f"MuJoCo backend: contact sensor references entity {entity_name!r}, which is not in "
                f"the scene (known: {sorted(entities)})."
            )
        spec = entities[entity_name].spec_fn()
        root = spec.bodies[1].name
        self._entity_root_body_cache[entity_name] = root
        return root

    def build_articulation_indexing(
        self,
        actuated_dof_names: list[str],
        entity_name: str = "robot",
    ):
        """Build ArticulationIndexing for the given entity in canonical joint order.

        Joint order is computed by a DFS walk of the kinematic body tree
        (siblings sorted alphabetically by bare body name at each level),
        emitting each body's inbound joint(s) when visited. This pins the
        order to the kinematic structure + names so it agrees with Genesis
        and Newton for the same robot, regardless of how each backend's
        parser flattened the tree internally. ``actuated_dof_names`` then
        filters that canonical list in canonical (not query) order.

        Args:
            actuated_dof_names: Regex patterns for actuated joints.
            entity_name: Which entity to index.

        Returns:
            ArticulationIndexing with canonical ↔ simulator mappings.
        """
        entity = self._scene[entity_name]
        all_entity_joint_names = list(entity.joint_names)
        # Scoped to this entity's own subtree — mjlab attaches it under
        # "{entity_name}/", and without the scope a second entity built from
        # the same model contributes identical bare joint names.
        canonical_full = _canonical_joint_order_mujoco(self._sim.mj_model, body_prefix=f"{entity_name}/")
        # Restrict canonical list to joints the entity actually exposes.
        entity_joint_set = set(all_entity_joint_names)
        canonical_actuatable = [n for n in canonical_full if n in entity_joint_set]

        if actuated_dof_names:
            matched_names, _ = filter_canonical_to_actuated(canonical_actuatable, actuated_dof_names)
        else:
            matched_names = list(canonical_actuatable)

        # An entity with zero actuated joints (e.g. a free-flying drone)
        # is a legitimate case — return an empty ArticulationIndexing
        # so the action manager can still operate via term-based actions
        # (PropellerThrustAction, etc.) that bypass the joint-PD path.
        if not matched_names:
            empty_long = torch.zeros(0, device=self.config.device, dtype=torch.long)
            empty_float = torch.zeros(0, device=self.config.device, dtype=torch.float32)
            return ArticulationIndexing(
                joint_names=(),
                sim_indices=empty_long,
                sim_to_canonical=empty_long.clone(),
                joint_limits_lower=empty_float,
                joint_limits_upper=empty_float.clone(),
            )

        # Look up each matched name's index within the entity's joint list.
        indices = [all_entity_joint_names.index(n) for n in matched_names]

        sim_indices = torch.tensor(indices, device=self.config.device, dtype=torch.long)
        num_joints = len(indices)
        sim_to_canonical = torch.zeros(num_joints, device=self.config.device, dtype=torch.long)
        for canonical_i, _sim_i in enumerate(sim_indices):
            sim_to_canonical[canonical_i] = canonical_i  # identity: RobotData indexes via sim_indices.

        # The hard (model) range, as Newton and Genesis report it. Consumers
        # derive the soft band themselves (ActionManager.soft_joint_limits_of
        # applies ``joint_limit_soft_factor``), so mjlab's
        # ``soft_joint_pos_limits`` here would apply a soft factor twice.
        hard_limits = entity.data.joint_pos_limits
        lower = hard_limits[0, sim_indices, 0]
        upper = hard_limits[0, sim_indices, 1]

        return ArticulationIndexing(
            joint_names=tuple(matched_names),
            sim_indices=sim_indices,
            sim_to_canonical=sim_to_canonical,
            joint_limits_lower=lower,
            joint_limits_upper=upper,
        )

    def step(self) -> None:
        """Advance physics by one control sub-interval.

        When ``substeps > 1``, executes multiple ``sim.step()`` calls
        at ``physics_dt / substeps`` each — matching Newton's internal
        substep loop. The outer ``_step_physics`` decimation loop
        calls this method ``decimation`` times per action, so the total
        physics time per action is ``physics_dt × decimation``.
        """
        for _ in range(self.config.substeps):
            self._sim.step()

    def forward(self) -> None:
        """Compute forward kinematics."""
        self._sim.forward()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset environments to initial state."""
        self._sim.reset(env_ids)
        self._scene.reset(env_ids)

    def update(self, dt: float) -> None:
        """Update scene (entities and sensors) after physics step."""
        self._scene.update(dt)

    def write_data_to_sim(self) -> None:
        """Write entity data to simulation."""
        self._scene.write_data_to_sim()

    def get_entity(self, entity_name: str) -> Entity:
        """Get an entity by name."""
        return self._scene[entity_name]

    def get_sensor(self, sensor_name: str) -> Any:
        """Get a sensor by name."""
        return self._scene.sensors.get(sensor_name)

    def find_body_names(self, body_names: list[str], entity_name: str = "robot") -> list[str]:
        """Find body names matching patterns (for GaitManager compatibility).

        Args:
            body_names: List of body name patterns to match.
            entity_name: Name of the entity to search in.

        Returns:
            List of matched body names.
        """
        entity = self.get_entity(entity_name)
        # Use mjlab's find_bodies API
        _, matched_names = entity.find_bodies(body_names, preserve_order=True)
        return matched_names

    def _set_kinematic_tree(self) -> None:
        """Build kinematic trees for all entities from a fresh MjSpec.

        Once the scene has been compiled, each entity's ``entity.spec``
        is attached by reference to the parent world spec, so calling
        ``to_xml()`` directly raises "cannot compile child spec if
        attached by reference to a parent spec". Falling back to
        ``spec.copy().to_xml()`` works around the compile guard but
        returns an empty ``<worldbody/>`` (the body hierarchy lives in
        the parent spec, not the copy).

        Instead we re-invoke the original ``spec_fn`` callable that
        was used to build the entity in the first place — for the
        standard ``EntityCfg`` path this is e.g.
        ``mujoco.MjSpec.from_file(...)``, which always returns a fresh
        standalone spec with the full body tree intact.
        """

        def _resolve(name: str):
            return ("mjcf_spec", self._scene.entities[name].cfg.spec_fn())

        self.trees = build_kinematic_trees(self._scene.entities.keys(), _resolve)
