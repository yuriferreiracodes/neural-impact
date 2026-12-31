"""The shoulder hit: two humans walk to each other, and red hits blue as they pass.

Red's right shoulder hits blue's left shoulder. The AI walks and keeps the balance. We only add
small helper forces: they keep both humans on their lines, turn red's chest, and make the hit
stronger. Red walks to +Y and blue walks to -Y, so X is the side.
"""

from math import radians

import mujoco
import numpy as np

from app.humanoid import Humanoid
from app.scenarios import Range

WALK_TIME_LIMIT = 5.0
# Distances between the two shoulders, in meters.
ARM_DOWN_DISTANCE = 2.5
WIND_UP_DISTANCE = 2.1
SWING_DISTANCE = 1.4
# Red walks a little to the side of blue. The shoulders meet, and the chests do not.
RED_LINE = 0.18
# Red leans into the hit with its shoulder, in N.
LUNGE = 250
# After the hit, red walks past blue on this side.
PASS_DISTANCE = 0.45
# 0 means that the chest looks to the front. At 90 degrees the right shoulder is in front.
# Red first takes the shoulder back, and then it swings the shoulder into blue.
WIND_UP_TURN = radians(-15)
SWING_TURN = radians(80)

# Each helper works like a spring (goal) with a damper (no shaking).
SIDE_SPRING, SIDE_DAMPER, SIDE_LIMIT = 2000, 300, 500  # In N.
HEADING_SPRING, HEADING_DAMPER = 150, 25  # In N*m.
CHEST_SPRING, CHEST_DAMPER, CHEST_LIMIT = 400, 30, 350  # In N*m.

HIT_TIME = 0.08
# Blue pushes back on red, but red gets the weaker side of the hit.
PUSH_BACK = 0.55
# The hit also pushes both humans apart to the sides, so red does not fall on blue.
PUSH_APART = 0.35
# Red keeps its shoulder in front for this time after the hit.
SWING_TIME = 0.25
# Red tries to walk on after the hit, but it loses its balance and falls too.
WALK_AWAY_TIME = 0.4
# Red is ready for the hit, so for this time it feels only a share of the shock.
READY_TIME = 1.5
RED_SHOCK_SHARE = 0.8
# Blue is surprised, so for this time its muscles protect it less.
BLUE_TONE_SHARE = 0.3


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
        self._start_time: float | None = None
        self._force = 0.0
        self.hit_time: float | None = None
        self.is_arm_down = False

    def start(self, force: float) -> None:
        self._force = force
        self._start_time = self._data.time

    def is_walking(self, human: Humanoid) -> bool:
        if self._start_time is None:
            return False
        if self.hit_time is None:
            return self._data.time < self._start_time + WALK_TIME_LIMIT
        return human is self._red and self._data.time < self.hit_time + WALK_AWAY_TIME

    def shock_share(self, human: Humanoid) -> float:
        """How much of a hit the human feels, from 0 to 1."""
        if self.hit_time is None:
            return 0.0 if self.is_walking(human) else 1.0
        return RED_SHOCK_SHARE if human is self._red and self._is_just_hit() else 1.0

    def _is_just_hit(self) -> bool:
        return self._data.time < self.hit_time + READY_TIME

    def update(self) -> None:
        """Set the helper forces for the next frame."""
        red, blue = self._red, self._blue
        for human in (red, blue):
            self._data.xfrc_applied[human.body_ids] = 0
        self.is_arm_down = False
        is_surprised = self.hit_time is not None and self._is_just_hit()
        blue.muscles.tone_share = BLUE_TONE_SHARE if is_surprised else 1.0
        if self.hit_time is None and self.is_walking(red) and self._shoulder_touches_blue():
            self.hit_time = self._data.time
        if not self.is_walking(red):
            return
        if self.hit_time is None:
            self._approach()
        else:
            self._pass()

    def _approach(self) -> None:
        front = self._shoulder_gap()
        self._keep_line(self._blue, -self._blue.position[0], direction=-1)
        self._keep_line(self._red, RED_LINE - self._red.position[0], direction=1)
        self.is_arm_down = front < ARM_DOWN_DISTANCE
        if front < SWING_DISTANCE:
            self._turn_chest(SWING_TURN)
            self._data.xfrc_applied[self._red.right_shoulder_id][1] = LUNGE
        elif front < WIND_UP_DISTANCE:
            self._turn_chest(WIND_UP_TURN)

    def _pass(self) -> None:
        since_hit = self._data.time - self.hit_time
        if since_hit < HIT_TIME:
            self._hit()
        if since_hit < SWING_TIME:
            self.is_arm_down = True
            self._turn_chest(SWING_TURN)
        else:
            self._keep_line(self._red, PASS_DISTANCE - self._red.position[0], direction=1)

    def _shoulder_gap(self) -> float:
        """How far blue's left shoulder is in front of red's right shoulder, in meters."""
        positions = self._data.xpos[:, 1]
        return positions[self._blue.left_shoulder_id] - positions[self._red.right_shoulder_id]

    def _shoulder_touches_blue(self) -> bool:
        bodies = self._model.geom_bodyid[self._data.contact.geom]
        # The collarbone (thorax) comes just before the shoulder. Both can hit first.
        shoulder = self._red.right_shoulder_id
        is_shoulder = np.isin(bodies, [shoulder - 1, shoulder])
        is_blue = np.isin(bodies, self._blue.upper_body_ids)
        return bool((is_shoulder.any(axis=1) & is_blue.any(axis=1)).any())

    def _keep_line(self, human: Humanoid, side_gap: float, direction: int) -> None:
        """No model walks perfectly straight. Direction is 1 for +Y and -1 for -Y."""
        force = self._data.xfrc_applied[human.pelvis_id]
        turn_speed, side_speed = self._data.cvel[human.pelvis_id][[2, 3]]
        push = SIDE_SPRING * side_gap - SIDE_DAMPER * side_speed
        force[0] = np.clip(push, -SIDE_LIMIT, SIDE_LIMIT)
        # The Z axis of the pelvis points to the front of the human.
        front = direction * self._data.xmat[human.pelvis_id].reshape(3, 3)[:2, 2]
        heading = np.arctan2(-front[0], front[1])
        force[5] = -HEADING_SPRING * heading - HEADING_DAMPER * turn_speed

    def _turn_chest(self, goal: float) -> None:
        chest = self._red.chest_id
        turn_speed = self._data.cvel[chest][2]
        torque = CHEST_SPRING * (goal - self.chest_turn) - CHEST_DAMPER * turn_speed
        self._data.xfrc_applied[chest][5] = np.clip(torque, -CHEST_LIMIT, CHEST_LIMIT)

    @property
    def chest_turn(self) -> float:
        """How much red's right shoulder is in front, in radians. See SWING_TURN."""
        # The X axis of the chest points to the left of the human.
        left = self._data.xmat[self._red.chest_id].reshape(3, 3)[:2, 0]
        return float(np.arctan2(-left[1], -left[0]))

    def _hit(self) -> None:
        strength = self._impulse.at(self._force) / HIT_TIME
        apart = PUSH_APART * strength
        self._data.xfrc_applied[self._blue.left_shoulder_id][:2] = [-apart, strength]
        self._data.xfrc_applied[self._red.right_shoulder_id][:2] = [apart, -PUSH_BACK * strength]
