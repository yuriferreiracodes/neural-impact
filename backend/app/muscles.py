"""Muscle strength of one human. The AI chooses the actions, this only limits the muscles.

Each joint has its own strength. A hit on the shoulder makes the shoulder weak,
the chest a little weak, and the foot almost not weak.
"""

import mujoco
import numpy as np

AXES_PER_JOINT = 3
MINIMUM_STRENGTH = 0.06
# Muscle tone: even after a hard hit, a human in the air is not a bag. It protects itself.
# The neck holds the head, and the arms catch the fall.
NECK_TONE = 0.5
TORSO_TONE = 0.2
ARM_TONE = 0.35
LEG_TONE = 0.2
NECK_PARTS = ("Neck", "Head")
TORSO_PARTS = ("Torso", "Spine", "Chest")
ARM_PARTS = ("Thorax", "Shoulder", "Elbow", "Wrist", "Hand")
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
        self._tone = np.array([_tone_of(model.body(body_id).name) for body_id in body_ids[1:]])
        self.reset()

    def reset(self) -> None:
        self.strength = np.ones(len(self._spread) - 1)  # The pelvis has no joint.
        # A surprised human is not ready, so it keeps less tone. 1 is the normal tone.
        self.tone_share = 1.0
        self._slowness = 0.0
        self._action: np.ndarray | None = None
        self._apply()

    @property
    def average(self) -> float:
        return float(self.strength.mean())

    def weaken(self, shocks: np.ndarray, body_shock: float = 0.0) -> None:
        """Shocks has one value per body part, and body_shock is for the whole body.

        A shock of 1 takes all the strength. The tone stays, but not in the part that is hit.
        """
        joint_shocks = (self._spread * (shocks + body_shock)).max(axis=1)[1:]
        tone = self.tone_share * self._tone * (1 - np.minimum(shocks[1:], 1))
        lowest = np.minimum(np.maximum(tone, MINIMUM_STRENGTH), self.strength)
        self.strength = np.clip(self.strength - joint_shocks, lowest, 1)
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


def _tone_of(body_name: str) -> float:
    part = body_name.split("_")[-1]
    if part in NECK_PARTS:
        return NECK_TONE
    if part in TORSO_PARTS:
        return TORSO_TONE
    return ARM_TONE if part in ARM_PARTS else LEG_TONE
