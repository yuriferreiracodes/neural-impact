"""Muscle strength of one human. The AI chooses the actions, this only limits the muscles.

Each joint has its own strength. A hit on the shoulder makes the shoulder weak,
the chest a little weak, and the foot almost not weak.
"""

import mujoco
import numpy as np

AXES_PER_JOINT = 3
MINIMUM_STRENGTH = 0.06
# How much of a hit goes from one body part to the next one.
SPREAD = 0.6
# Extra damping is like moving in water. A weak body needs a little, or it shakes.
# A human that stands up needs more, or it jumps.
WEAK_DAMPING = 1.0
SLOW_DAMPING = 5.0
# Part of a new action that the muscles use at once. The rest comes later.
FAST_RESPONSE = 0.8
SLOW_RESPONSE = 0.3


class Muscles:
    def __init__(
        self, model: mujoco.MjModel, body_ids: np.ndarray, actions: slice, speeds: slice
    ) -> None:
        self._model = model
        self._actions = actions
        # The first 6 speeds move the whole body. They have no muscles.
        self._joints = slice(speeds.start + 6, speeds.stop)
        self._full_force = model.actuator_forcerange[actions].copy()
        self._full_damping = model.dof_damping[self._joints].copy()
        self._spread = SPREAD ** _body_distances(model, body_ids)
        self.reset()

    def reset(self) -> None:
        self.strength = np.ones(len(self._spread) - 1)  # The pelvis has no joint.
        self._slowness = 0.0
        self._action: np.ndarray | None = None
        self._apply()

    @property
    def average(self) -> float:
        return float(self.strength.mean())

    def weaken(self, shocks: np.ndarray) -> None:
        """Shocks has one value per body part. A shock of 1 takes all the strength."""
        joint_shocks = (self._spread * shocks).max(axis=1)[1:]
        self.strength = np.clip(self.strength - joint_shocks, MINIMUM_STRENGTH, 1)
        self._apply()

    def recover(self, amount: float, slowness: float) -> None:
        """Slowness goes from 0 to 1. It keeps strong muscles slow, for example after a fall."""
        self.strength = np.minimum(self.strength + amount, 1)
        self._slowness = slowness
        self._apply()

    def smooth(self, action: np.ndarray) -> np.ndarray:
        """Mix the new action with the last one. Weak joints change more slowly."""
        if self._action is None:
            self._action = action
        response = SLOW_RESPONSE + (FAST_RESPONSE - SLOW_RESPONSE) * self._per_axis()
        self._action = self._action + response * (action - self._action)
        return self._action

    def _per_axis(self) -> np.ndarray:
        return np.repeat(self.strength, AXES_PER_JOINT)

    def _apply(self) -> None:
        strength = self._per_axis()
        self._model.actuator_forcerange[self._actions] = strength[:, None] * self._full_force
        self._model.dof_damping[self._joints] = self._full_damping * (
            1 + np.maximum(WEAK_DAMPING * (1 - strength), SLOW_DAMPING * self._slowness)
        )


def _body_distances(model: mujoco.MjModel, body_ids: np.ndarray) -> np.ndarray:
    """Number of joints between each pair of body parts."""
    count = len(body_ids)
    distances = np.full((count, count), np.inf)
    np.fill_diagonal(distances, 0)
    for child in range(1, count):
        parent = model.body_parentid[body_ids[child]] - body_ids[0]
        # Parents come before children, so the parent row is ready.
        distances[child, :child] = distances[parent, :child] + 1
        distances[:child, child] = distances[child, :child]
    return distances
