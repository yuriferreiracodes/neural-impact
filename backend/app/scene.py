"""Builds MuJoCo worlds and describes their shapes for the browser."""

from collections.abc import Callable
from pathlib import Path

import humenv
import mujoco
import numpy as np

from app.humanoid import TERRAIN_GROUP

ROBOT_FILE = Path(humenv.__file__).parent / "assets" / "robot.xml"
# HumEnv trained the AI model with this physics step.
PHYSICS_STEP = 1 / 450

SHAPE_NAMES = {
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
}


def human_prefix(index: int) -> str:
    return f"human{index}_"


def build_model(human_count: int, add_props: Callable[[mujoco.MjSpec], None]) -> mujoco.MjModel:
    world = mujoco.MjSpec()
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    world.option.timestep = PHYSICS_STEP
    # Same floor contact as HumEnv.
    world.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[100, 100, 0.2],
        group=TERRAIN_GROUP,
        condim=3,
        friction=[0.7, 0.005, 0.0001],
        solimp=[0.99, 0.99, 0.003, 0.5, 2],
        solref=[0.015, 1],
        margin=0.001,
    )
    add_props(world)
    for index in range(human_count):
        _add_human(world, human_prefix(index))
    return world.compile()


def _add_human(world: mujoco.MjSpec, prefix: str) -> None:
    human = mujoco.MjSpec.from_file(str(ROBOT_FILE))
    for item in [*human.worldbody.geoms, *human.worldbody.lights, *human.worldbody.cameras]:
        item.delete()
    world.attach(human, prefix=prefix, frame=world.worldbody.add_frame())


def moving_body_ids(model: mujoco.MjModel) -> np.ndarray:
    """Every body but the world, which never moves."""
    return np.arange(1, model.nbody)


def describe_bodies(model: mujoco.MjModel) -> list[dict]:
    """Name and first position of each body. The browser uses it to make the mannequin."""
    positions = np.zeros((model.nbody, 3))
    bodies = []
    for body_id in moving_body_ids(model):
        parent = model.body_parentid[body_id]
        # The human starts at 0, so each position is relative to its own human or prop.
        if parent != 0:
            positions[body_id] = positions[parent] + model.body_pos[body_id]
        bodies.append({"name": model.body(body_id).name, "start": positions[body_id].tolist()})
    return bodies


def describe_shapes(model: mujoco.MjModel) -> list[dict]:
    """The browser draws the same shapes that the physics uses."""
    shapes = []
    for geom_id in range(model.ngeom):
        shape_name = SHAPE_NAMES.get(model.geom_type[geom_id])
        if shape_name is None:  # The browser draws its own floor.
            continue
        body_id = int(model.geom_bodyid[geom_id])
        shapes.append(
            {
                "name": model.geom(geom_id).name,
                "body": body_id - 1,  # -1 means a fixed shape.
                "shape": shape_name,
                "size": model.geom_size[geom_id].tolist(),
                "position": model.geom_pos[geom_id].tolist(),
                "rotation": model.geom_quat[geom_id].tolist(),
            }
        )
    return shapes
