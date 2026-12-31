"""One human in the MuJoCo world: its body, senses, and muscles."""

from math import radians
from types import SimpleNamespace

import mujoco
import numpy as np
from humenv.env import compute_humanoid_self_obs_v2

from app.muscles import Muscles

BODY_COUNT = 24
JOINT_POSITION_COUNT = 76
JOINT_SPEED_COUNT = 75
ACTION_COUNT = 69
TERRAIN_GROUP = 3

STANDING_HEIGHT = 0.75
GROUND_HEIGHT = 0.45
UPRIGHT_LIMIT = 0.8

# A sudden speed change of the chest is a shock for the whole body.
SAFE_SPEED_CHANGE = 0.6  # Running makes changes up to 0.5 m/s.
SHOCK_PER_SPEED_CHANGE = 1.7
# A contact is a shock for the body part that it touches. Impulses are in N*s.
SAFE_IMPULSE = 25.0  # Body weight on the ground gives about 9.
SHOCK_PER_IMPULSE = 1 / 60
# A box, a ball, or another human is a surprise, so it counts more than the ground.
SURPRISE_FACTOR = 3.0
# A slow object, for example a log that lies on the legs, is like the ground. In m/s.
SURPRISE_SPEED = 1.0

# After a fall the human rests, and then the strength comes back slowly.
REST_TIME = 0.8
RISE_TIME = 2.0
# If the human is not up after this time, it tries harder: it can move fast again.
SLOW_RISE_TIME = 3.0
# Below this strength, the human protects itself when it loses balance.
PROTECT_STRENGTH = 0.7
STANDING_RECOVERY = 0.5
RISING_RECOVERY = 0.3
# After it stands up, the human needs this time to move at full speed again.
CAREFUL_TIME = 1.5

# Joint angles, in degrees, that put the right arm down and a little back.
RIGHT_ARM_DOWN = {
    "R_Shoulder_x": 0,
    "R_Shoulder_y": -35,
    "R_Shoulder_z": 75,
    "R_Elbow_x": 0,
    "R_Elbow_y": 10,
    "R_Elbow_z": 0,
}


class Humanoid:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str) -> None:
        self._model = model
        self._data = data
        self.pelvis_id = model.body(f"{prefix}Pelvis").id
        self.chest_id = model.body(f"{prefix}Chest").id
        self.right_shoulder_id = model.body(f"{prefix}R_Shoulder").id
        self.left_shoulder_id = model.body(f"{prefix}L_Shoulder").id
        self.body_ids = np.arange(self.pelvis_id, self.pelvis_id + BODY_COUNT)
        # The legs come first, and then the torso, the head, and the arms.
        self.upper_body_ids = np.arange(model.body(f"{prefix}Torso").id, self.body_ids[-1] + 1)
        joint = model.joint(f"{prefix}Pelvis")
        self._positions = slice(joint.qposadr[0], joint.qposadr[0] + JOINT_POSITION_COUNT)
        self._speeds = slice(joint.dofadr[0], joint.dofadr[0] + JOINT_SPEED_COUNT)
        first_action = model.actuator(f"{prefix}L_Hip_x").id
        self._actions = slice(first_action, first_action + ACTION_COUNT)
        self._right_arm_down = {
            model.actuator(f"{prefix}{name}").id - first_action: _action_for(
                model, f"{prefix}{name}", radians(angle)
            )
            for name, angle in RIGHT_ARM_DOWN.items()
        }
        first_sensor = model.sensor(f"{prefix}sensor_Pelvis_framelinvel").adr[0]
        self._sensors = slice(first_sensor, first_sensor + 2 * 3 * BODY_COUNT)
        self._chest_speed_address = model.sensor(f"{prefix}sensor_Chest_framelinvel").adr[0]
        self._feet = [
            model.body(f"{prefix}{name}").id - self.pelvis_id
            for name in ("L_Ankle", "L_Toe", "R_Ankle", "R_Toe")
        ]
        self.muscles = Muscles(model, self.body_ids, self._actions, self._speeds)
        self._forget_impacts()

    def _forget_impacts(self) -> None:
        self._was_down = False
        self._rest_left = 0.0
        self._rising_for = 0.0
        self._slowness = 0.0
        self._last_chest_speed = np.zeros(3)
        self._impulses = np.zeros(BODY_COUNT)
        self.muscles.reset()

    @property
    def strength(self) -> float:
        return self.muscles.average

    @property
    def is_rising(self) -> bool:
        return self._was_down and self._rest_left == 0

    @property
    def is_resting(self) -> bool:
        return self._rest_left > 0

    @property
    def rise_progress(self) -> float:
        """From 0 (starts to stand up) to 1 (must be ready to stand)."""
        return min(self._rising_for / RISE_TIME, 1.0)

    @property
    def must_protect(self) -> bool:
        return self.strength < PROTECT_STRENGTH and not self._is_standing()

    def collect_contacts(self, seconds: float) -> None:
        """Remember how hard each body part is hit. Seconds is the time since the last call."""
        impulses = np.zeros(BODY_COUNT)
        force = np.zeros(6)
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            parts = self._model.geom_bodyid[contact.geom] - self.pelvis_id
            is_mine = (parts >= 0) & (parts < BODY_COUNT)
            if is_mine.sum() != 1:  # Both sides are mine when I touch myself.
                continue
            part = parts[is_mine][0]
            is_surprise = self._speed_of(contact.geom[~is_mine][0]) > SURPRISE_SPEED
            # Steps are not hits. To stand up, the human also pushes the ground.
            if not is_surprise and (part in self._feet or self.is_rising):
                continue
            mujoco.mj_contactForce(self._model, self._data, index, force)
            factor = SURPRISE_FACTOR if is_surprise else 1.0
            impulses[part] += factor * abs(force[0]) * seconds
        self._impulses = np.maximum(self._impulses, impulses)

    def _speed_of(self, geom_id: int) -> float:
        velocity = np.zeros(6)  # 3 turn speeds, then 3 move speeds.
        kind = mujoco.mjtObj.mjOBJ_GEOM
        mujoco.mj_objectVelocity(self._model, self._data, kind, geom_id, velocity, 0)
        return float(np.linalg.norm(velocity[3:]))

    def update_muscles(self, seconds: float, shock_share: float = 1.0) -> None:
        """Weaken the muscles after hits and let them recover.

        A human that expects a hit is ready for it, so it feels only a share of the shock.
        """
        shocks = np.maximum(self._impulses - SAFE_IMPULSE, 0) * SHOCK_PER_IMPULSE
        self._impulses[:] = 0
        address = self._chest_speed_address
        chest_speed = self._data.sensordata[address : address + 3].copy()
        speed_change = float(np.linalg.norm(chest_speed - self._last_chest_speed))
        self._last_chest_speed = chest_speed
        if not self.is_rising:
            shocks += max(0.0, speed_change - SAFE_SPEED_CHANGE) * SHOCK_PER_SPEED_CHANGE
        self.muscles.weaken(shock_share * shocks)
        rate = self._recovery_rate(seconds)
        must_be_slow = self._was_down and self._rising_for < SLOW_RISE_TIME
        self._slowness = max(float(must_be_slow), self._slowness - seconds / CAREFUL_TIME)
        self.muscles.recover(rate * seconds, self._slowness)

    def _recovery_rate(self, seconds: float) -> float:
        if self._is_standing():
            self._was_down = False
        elif self._height() < GROUND_HEIGHT and not self._was_down:
            self._was_down = True
            self._rest_left = REST_TIME
            self._rising_for = 0.0
        self._rest_left = max(0.0, self._rest_left - seconds)
        if self._rest_left > 0:
            return 0.0
        self._rising_for += seconds
        return RISING_RECOVERY if self._was_down else STANDING_RECOVERY

    @property
    def position(self) -> np.ndarray:
        return self._data.xpos[self.pelvis_id]

    @property
    def pose(self) -> np.ndarray:
        return self._data.qpos[self._positions].copy()

    @property
    def joint_speeds(self) -> np.ndarray:
        return self._data.qvel[self._speeds][6:].copy()  # The first 6 move the whole body.

    def place(self, pose: np.ndarray, position: tuple[float, float, float], yaw: float) -> None:
        """Put the human in a pose. Yaw is the turn around the up axis, in radians."""
        turn = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        rotation = np.zeros(4)
        mujoco.mju_mulQuat(rotation, turn, pose[3:7])
        placed = pose.copy()
        placed[:3] = [position[0], position[1], pose[2] + position[2]]
        placed[3:7] = rotation
        self._data.qpos[self._positions] = placed
        self._data.qvel[self._speeds] = 0
        self._forget_impacts()

    def apply_action(self, action: np.ndarray) -> None:
        self._data.ctrl[self._actions] = self.muscles.smooth(action)

    def with_right_arm_down(self, action: np.ndarray) -> np.ndarray:
        """The AI moves the arms when it walks. This keeps the hand away from the other human."""
        changed = action.copy()
        changed[list(self._right_arm_down)] = list(self._right_arm_down.values())
        return changed

    def ground_height(self) -> float:
        """Height of the floor or stair below the pelvis."""
        groups = np.zeros(6, dtype=np.uint8)
        groups[TERRAIN_GROUP] = 1
        hit_geom = np.zeros(1, dtype=np.int32)
        down = np.array([0.0, 0.0, -1.0])
        distance = mujoco.mj_ray(
            self._model, self._data, self.position, down, groups, 1, -1, hit_geom
        )
        return float(self.position[2] - distance) if distance >= 0 else 0.0

    def observe(self) -> np.ndarray:
        """What the AI model sees. HumEnv makes it, so it matches the training data."""
        positions = self._data.xpos[self.body_ids].copy()
        positions[:, 2] -= self.ground_height()
        # HumEnv skips row 0, because row 0 is the world in its own scene.
        body_view = SimpleNamespace(
            xpos=np.vstack([np.zeros((1, 3)), positions]),
            xquat=np.vstack([np.zeros((1, 4)), self._data.xquat[self.body_ids]]),
            sensordata=self._data.sensordata[self._sensors],
        )
        parts = compute_humanoid_self_obs_v2(
            self._model, body_view, upright_start=False, root_height_obs=True, humanoid_type="smpl"
        )
        return np.concatenate([part.ravel() for part in parts.values()])

    def status(self) -> str:
        """A label for the screen. It only measures the body, it does not control it."""
        if self._is_standing():
            return "Balanced"
        if self._height() < GROUND_HEIGHT:
            return "On the ground"
        return "Standing up" if self._was_down else "Losing balance"

    def _height(self) -> float:
        return float(self.position[2]) - self.ground_height()

    def _is_standing(self) -> bool:
        # The Y axis of the chest points to the head. Index 7 is its up part.
        upright = self._data.xmat[self.chest_id][7]
        return self._height() > STANDING_HEIGHT and upright > UPRIGHT_LIMIT


def _action_for(model: mujoco.MjModel, actuator: str, angle: float) -> float:
    """The action that moves a joint to this angle. Muscle force = gain * action + bias."""
    muscle = model.actuator(actuator)
    return -(muscle.biasprm[0] + muscle.biasprm[1] * angle) / muscle.gainprm[0]
