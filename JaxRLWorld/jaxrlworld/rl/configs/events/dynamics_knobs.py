"""Physics parameters a viewer can turn while the policy runs.

A knob is a ``mode="manual"`` event term built on one of the unified
domain-randomization terms (``envs/mdp/events/dr/unified.py``): the
viewer's Dynamics panel runs it with the slider value as a degenerate
range ``(v, v)``, so the term writes exactly that value through the same
per-simulator code path training randomizes with, on every backend.
Being an event term, it is also declared to the MuJoCo backend's
per-env model-field expansion like any other DR term.

Scale knobs multiply the model's own value (the terms scale the snapshot
taken at build, so moving a slider back and forth never compounds);
``1.0`` is the model as built.
"""

from __future__ import annotations

from dataclasses import dataclass

from jaxrlworld.rl.configs.scene.entity_selector import SceneEntitySelector

from .event_term_config import EventTermConfig

__all__ = ["DynamicsKnobTerm", "add_dynamics_knobs", "default_dynamics_knobs"]

_DR = "jaxrlworld.rl.envs.mdp.events.dr.unified"


@dataclass
class DynamicsKnobTerm(EventTermConfig):
    """A manual DR term with the slider that drives it.

    ``params[range_param]`` is the value the term was built with
    (``(nominal, nominal)``); the panel passes ``(v, v)`` in its place.
    ``coupled`` names another knob whose value goes into one more range
    param of this term on every write, ``(param, knob)``: MuJoCo's
    implicit PD writes Kp and Kd together, so the Kp knob carries the
    Kd slider's value and the other way round.
    """

    label: str = ""
    range_param: str = ""
    nominal: float = 1.0
    low: float = 0.0
    high: float = 2.0
    step: float = 0.05
    coupled: tuple[str, str] | None = None


def _scale_knob(func: str, range_param: str, label: str, low: float, high: float, entity: str) -> DynamicsKnobTerm:
    return DynamicsKnobTerm(
        func=f"{_DR}:{func}",
        mode="manual",
        params={
            "asset_cfg": SceneEntitySelector(name=entity),
            range_param: (1.0, 1.0),
            "operation": "scale",
            "distribution": "uniform",
        },
        label=label,
        range_param=range_param,
        nominal=1.0,
        low=low,
        high=high,
        step=0.05,
    )


def default_dynamics_knobs(entity: str = "robot") -> dict[str, DynamicsKnobTerm]:
    """Scale knobs every backend supports, on every body / joint of ``entity``.

    kp / kd scale the driven robot's actuators. Absolute-only terms (joint
    Coulomb friction, passive damping on Genesis) are left out: their
    slider would have no model value to return to.
    """
    kp = _scale_knob("randomize_pd_gains", "kp_range", "Kp ×", 0.2, 3.0, entity)
    kd = _scale_knob("randomize_pd_gains", "kd_range", "Kd ×", 0.2, 3.0, entity)
    mass = _scale_knob("randomize_body_mass", "mass_range", "Mass ×", 0.3, 3.0, entity)
    # Genesis takes the link subset explicitly; every body of the entity.
    mass.params["asset_cfg"] = SceneEntitySelector(name=entity, body_names=(".*",))
    kp.coupled = ("kd_range", "viewer_kd")
    kd.coupled = ("kp_range", "viewer_kp")
    return {
        "viewer_friction": _scale_knob("randomize_friction", "friction_range", "Friction ×", 0.0, 3.0, entity),
        "viewer_mass": mass,
        "viewer_kp": kp,
        "viewer_kd": kd,
        "viewer_armature": _scale_knob("randomize_joint_armature", "armature_range", "Armature ×", 0.0, 5.0, entity),
    }


def add_dynamics_knobs(event_cfg: object, knobs: dict[str, DynamicsKnobTerm]) -> None:
    """Register ``knobs`` on an ``EventConfig`` instance, before the env is built."""
    for name, knob in knobs.items():
        setattr(event_cfg, name, knob)  # dynamic-attr: term names are data (the knob table's keys)
