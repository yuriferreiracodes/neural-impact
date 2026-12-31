"""The shoulder hit: red runs and hits blue's left shoulder with its right shoulder.

The AI runs and keeps the balance. We only add small helper forces: they keep red on its line,
turn its chest, and make the hit stronger. Red runs to +Y, so X is the side.
"""

from math import radians

import mujoco
import numpy as np

from app.humanoid import Humanoid
from app.scenarios import Range

RUN_TIME_LIMIT = 4.0
# Distances between the two shoulders, in meters.
ARM_DOWN_DISTANCE = 2.0
TURN_DISTANCE = 1.3
# Red runs a little to the side of blue. The shoulders meet, and the chests do not.
SIDE_DISTANCE = 0.06
# 0 means that the chest looks to blue. At 90 degrees the shoulder points to blue.
CHEST_TURN = radians(80)

# Each helper works like a spring (goal) with a damper (no shaking).
SIDE_SPRING, SIDE_DAMPER, SIDE_LIMIT = 600, 120, 250  # In N.
HEADING_SPRING, HEADING_DAMPER = 60, 10  # In N*m.
CHEST_SPRING, CHEST_DAMPER, CHEST_LIMIT = 150, 12, 150  # In N*m.

HIT_TIME = 0.08
# Blue pushes back on red. With all of the force (1.0), red falls more often.
PUSH_BACK = 0.7
# After the hit, red runs a little more. It expects the hit, so its muscles stay strong.
FOLLOW_TIME = 0.4
BRACE_TIME = 1.2


class ShoulderCharge:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        red: Humanoid,
        blue: Humanoid,
        impulse: Range,
    ) -> None:
        self._model = model
        self._data = data
        self._red = red
        self._blue = blue
        self._impulse = impulse
        self.reset()

    def reset(self) -> None:
        self.is_running = False
        self.is_arm_down = False
        self.hit_time: float | None = None

    def start(self, force: float) -> None:
        self.is_running = True
        self._force = force
        self._start_time = self._data.time

    @property
    def is_braced(self) -> bool:
        if self.hit_time is None:
            return self.is_running
        return self._data.time < self.hit_time + BRACE_TIME

    def update(self) -> None:
        """Set the helper forces for the next frame."""
        red, blue = self._red, self._blue
        for body_id in (red.pelvis_id, red.chest_id, red.right_shoulder_id, blue.left_shoulder_id):
            self._data.xfrc_applied[body_id] = 0
        self._update_phase()
        if not self.is_running:
            self.is_arm_down = False
            return
        side, front = self._shoulder_gap()
        self.is_arm_down = front < ARM_DOWN_DISTANCE
        if front < TURN_DISTANCE:
            self._turn_chest()
        if self.hit_time is None:
            self._keep_line(side)
        elif self._data.time < self.hit_time + HIT_TIME:
            self._hit()

    def _update_phase(self) -> None:
        if not self.is_running:
            return
        if self.hit_time is None and self._shoulder_touches_blue():
            self.hit_time = self._data.time
        if self.hit_time is None:
            self.is_running = self._data.time < self._start_time + RUN_TIME_LIMIT
        else:
            self.is_running = self._data.time < self.hit_time + FOLLOW_TIME

    def _shoulder_gap(self) -> np.ndarray:
        """From red's right shoulder to blue's left shoulder: side and front, in meters."""
        positions = self._data.xpos
        return (positions[self._blue.left_shoulder_id] - positions[self._red.right_shoulder_id])[:2]

    def _shoulder_touches_blue(self) -> bool:
        bodies = self._model.geom_bodyid[self._data.contact.geom]
        # The collarbone (thorax) comes just before the shoulder. Both can hit first.
        shoulder = self._red.right_shoulder_id
        is_shoulder = np.isin(bodies, [shoulder - 1, shoulder])
        is_blue = np.isin(bodies, self._blue.upper_body_ids)
        return bool((is_shoulder.any(axis=1) & is_blue.any(axis=1)).any())

    def _keep_line(self, side_gap: float) -> None:
        """No model runs perfectly straight. Keep red on the way to blue's shoulder."""
        pelvis = self._red.pelvis_id
        force = self._data.xfrc_applied[pelvis]
        turn_speed, side_speed = self._data.cvel[pelvis][[2, 3]]
        push = SIDE_SPRING * (side_gap + SIDE_DISTANCE) - SIDE_DAMPER * side_speed
        force[0] = np.clip(push, -SIDE_LIMIT, SIDE_LIMIT)
        # The Z axis of the pelvis points to the front of the human.
        front = self._data.xmat[pelvis].reshape(3, 3)[:2, 2]
        heading = np.arctan2(-front[0], front[1])
        force[5] = -HEADING_SPRING * heading - HEADING_DAMPER * turn_speed

    def _turn_chest(self) -> None:
        chest = self._red.chest_id
        turn_speed = self._data.cvel[chest][2]
        torque = CHEST_SPRING * (CHEST_TURN - self.chest_turn) - CHEST_DAMPER * turn_speed
        self._data.xfrc_applied[chest][5] = np.clip(torque, -CHEST_LIMIT, CHEST_LIMIT)

    @property
    def chest_turn(self) -> float:
        """How much the right shoulder is in front, in radians. See CHEST_TURN."""
        # The X axis of the chest points to the left of the human.
        left = self._data.xmat[self._red.chest_id].reshape(3, 3)[:2, 0]
        return float(np.arctan2(-left[1], -left[0]))

    def _hit(self) -> None:
        strength = self._impulse.at(self._force) / HIT_TIME
        self._data.xfrc_applied[self._blue.left_shoulder_id][1] = strength
        self._data.xfrc_applied[self._red.right_shoulder_id][1] = -PUSH_BACK * strength
