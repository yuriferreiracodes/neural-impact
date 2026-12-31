"""The scenarios. Each one only starts an impact. Physics and AI do the rest."""

from collections.abc import Callable
from dataclasses import dataclass
from math import cos, pi, radians, sin
from typing import Literal, get_args

import mujoco

from app.humanoid import TERRAIN_GROUP

ScenarioId = Literal[
    "falling_box",
    "human_collision",
    "push",
    "stair_fall",
    "ball_impact",
    "wrecking_ball",
    "rolling_log",
]

PROP_NAME = "prop"
PROP_HOLD_NAME = "prop_hold"

CABLE_LENGTH = 2.4
CABLE_ANGLE = radians(50)

STAIR_COUNT = 6
STAIR_HEIGHT = 0.17
STAIR_DEPTH = 0.3
PLATFORM_HEIGHT = STAIR_COUNT * STAIR_HEIGHT


@dataclass(frozen=True)
class Range:
    """Turns the force slider (0 to 1) into a physical value."""

    low: float
    high: float

    def at(self, force: float) -> float:
        return self.low + (self.high - self.low) * force


@dataclass(frozen=True)
class HumanStart:
    position: tuple[float, float, float] = (0, 0, 0)
    yaw: float = 0  # With yaw 0 the human looks to -Y.


@dataclass(frozen=True)
class Scenario:
    humans: tuple[HumanStart, ...] = (HumanStart(),)
    add_props: Callable[[mujoco.MjSpec], None] = lambda world: None
    # A free prop flies in this direction, in m/s.
    # A prop on a cable turns around this axis, in rad/s.
    prop_speed: Range | None = None
    prop_direction: tuple[float, float, float] = (0, 0, 0)
    # Push strength in N*s (force x time) on the chest.
    push: Range | None = None
    push_direction: tuple[float, float, float] = (0, 0, 0)
    # The last human runs and hits the first one with its shoulder. Hit strength in N*s.
    charge: Range | None = None


def _add_held_prop(world: mujoco.MjSpec, position: list[float], **shape: object) -> None:
    """Add a free object. A weld holds it in the air until the scenario starts."""
    body = world.worldbody.add_body(name=PROP_NAME, pos=position)
    body.add_freejoint()
    body.add_geom(name=PROP_NAME, condim=4, friction=[0.8, 0.01, 0.001], **shape)
    _hold_prop(world)


def _hold_prop(world: mujoco.MjSpec) -> None:
    hold = world.add_equality(
        name=PROP_HOLD_NAME,
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1=PROP_NAME,
    )
    hold.data[10] = 1  # Hold the rotation as strongly as the position.


def _add_box(world: mujoco.MjSpec) -> None:
    half_size = [0.25, 0.25, 0.25]
    _add_held_prop(
        world, [0.08, -0.12, 3.2], type=mujoco.mjtGeom.mjGEOM_BOX, size=half_size, mass=35
    )


def _add_ball(world: mujoco.MjSpec) -> None:
    _add_held_prop(
        world, [0, -3.5, 1.35], type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.22, 0, 0], mass=12
    )


def _add_wrecking_ball(world: mujoco.MjSpec) -> None:
    """A heavy ball on a cable. It starts high on the side and swings down."""
    body = world.worldbody.add_body(
        name=PROP_NAME,
        pos=[0, 0, CABLE_LENGTH + 1.2],
        quat=[cos(CABLE_ANGLE / 2), 0, sin(CABLE_ANGLE / 2), 0],
    )
    body.add_joint(name=PROP_NAME, type=mujoco.mjtJoint.mjJNT_BALL, damping=15)
    body.add_geom(
        name=PROP_NAME,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.25, 0, 0],
        pos=[0, 0, -CABLE_LENGTH],
        mass=22,
    )
    body.add_geom(
        name="cable",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.015, 0, 0],
        fromto=[0, 0, 0, 0, 0, -CABLE_LENGTH],
        mass=0.5,
        contype=0,  # The cable touches nothing.
        conaffinity=0,
    )
    _hold_prop(world)


def _add_log(world: mujoco.MjSpec) -> None:
    _add_held_prop(
        world,
        [0, -2.6, 0.19],
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.17, 0, 0],
        fromto=[-0.6, 0, 0, 0.6, 0, 0],
        mass=90,
    )


def _add_stairs(world: mujoco.MjSpec) -> None:
    _add_step(world, "platform", front=0.35, back=2.35, height=PLATFORM_HEIGHT)
    for index in range(1, STAIR_COUNT):
        back = 0.35 - (index - 1) * STAIR_DEPTH
        height = PLATFORM_HEIGHT - index * STAIR_HEIGHT
        _add_step(world, f"stair{index}", front=back - STAIR_DEPTH, back=back, height=height)


def _add_step(world: mujoco.MjSpec, name: str, front: float, back: float, height: float) -> None:
    world.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0, (front + back) / 2, height / 2],
        size=[1.1, (back - front) / 2, height / 2],
        group=TERRAIN_GROUP,
        friction=[0.7, 0.005, 0.0001],
    )


SCENARIOS: dict[ScenarioId, Scenario] = {
    "falling_box": Scenario(add_props=_add_box, prop_speed=Range(1, 11), prop_direction=(0, 0, -1)),
    "human_collision": Scenario(
        # Blue turns a little, so its left shoulder is nearer to red.
        humans=(
            HumanStart((-0.05, -0.5, 0), yaw=radians(-30)),
            HumanStart((0.05, -5.5, 0), yaw=pi),
        ),
        charge=Range(80, 200),
    ),
    "push": Scenario(push=Range(60, 320), push_direction=(0, 1, 0)),
    "stair_fall": Scenario(
        humans=(HumanStart((0, 0.65, PLATFORM_HEIGHT)),),
        add_props=_add_stairs,
        push=Range(60, 260),
        push_direction=(0, -1, 0),
    ),
    "ball_impact": Scenario(add_props=_add_ball, prop_speed=Range(6, 26), prop_direction=(0, 1, 0)),
    "wrecking_ball": Scenario(
        add_props=_add_wrecking_ball, prop_speed=Range(0, 3.5), prop_direction=(0, -1, 0)
    ),
    "rolling_log": Scenario(add_props=_add_log, prop_speed=Range(3, 10), prop_direction=(0, 1, 0)),
}

assert set(SCENARIOS) == set(get_args(ScenarioId))
