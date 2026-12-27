"""Runs one scenario: MuJoCo moves the bodies and the AI model moves the muscles."""

from copy import deepcopy
from functools import cache
from math import radians
from typing import NamedTuple

import mujoco
import numpy as np

from app.ai_model import AiModel
from app.humanoid import Humanoid
from app.scenarios import PROP_HOLD_NAME, PROP_NAME, SCENARIOS, ScenarioId
from app.scene import PHYSICS_STEP, build_model, human_prefix, moving_body_ids

STEPS_PER_FRAME = 5
FRAMES_PER_ACTION = 3  # The AI model acts 30 times per second.
FRAME_TIME = PHYSICS_STEP * STEPS_PER_FRAME
ACTION_TIME = FRAME_TIME * FRAMES_PER_ACTION

LAUNCH_DELAY = 0.6
PUSH_TIME = 0.15
RUN_TIME_LIMIT = 4.0
# The runner turns its shoulder to the front, and then its legs push it into the other human.
SHOULDER_DISTANCE = 1.2
CHARGE_DISTANCE = 0.8
FOLLOW_TIME = 0.3
# The human walks first and then goes faster. This keeps it on the way.
WALK_TIME = 0.5
SPEED_UP_TIME = 1.5
SETTLE_FRAMES = 180

# The T-pose from HumEnv: body up, pelvis 0.94 m above the floor.
T_POSE = np.zeros(76)
T_POSE[2:5] = [0.94, np.sqrt(0.5), np.sqrt(0.5)]


class UnstablePhysicsError(RuntimeError):
    pass


@cache
def scenario_model(scenario_id: ScenarioId) -> mujoco.MjModel:
    scenario = SCENARIOS[scenario_id]
    return build_model(len(scenario.humans), scenario.add_props)


class Player(NamedTuple):
    ai: AiModel
    rest_pose: np.ndarray


def create_player(ai: AiModel) -> Player:
    """Let the AI go from the T-pose to its own standing pose."""
    simulation = Simulation("push", Player(ai, T_POSE))
    for _ in range(SETTLE_FRAMES):
        simulation.advance_frame()
    return Player(ai, simulation.humans[0].pose)


class Simulation:
    def __init__(
        self,
        scenario_id: ScenarioId,
        player: Player,
        has_muscle_rules: bool = True,
    ) -> None:
        self.scenario = SCENARIOS[scenario_id]
        # Muscle strength changes the model, so each simulation has its own copy.
        self.model = deepcopy(scenario_model(scenario_id))
        self.data = mujoco.MjData(self.model)
        self.humans = [
            Humanoid(self.model, self.data, human_prefix(index))
            for index in range(len(self.scenario.humans))
        ]
        self._runner = self.humans[-1] if self.scenario.charge else None
        self._ai = player.ai
        self._player = player
        self._has_muscle_rules = has_muscle_rules
        self._body_ids = moving_body_ids(self.model)
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for human, start in zip(self.humans, self.scenario.humans, strict=True):
            turn = radians(self._ai.run_turn) if human is self._runner else 0.0
            human.place(self._player.rest_pose, start.position, start.yaw + turn)
        mujoco.mj_forward(self.model, self.data)
        self._frame = 0
        self._force: float | None = None
        self._launched = False
        self._running = False
        self._charge_time: float | None = None

    def start(self, force: float) -> None:
        """Begin the scenario. Force goes from 0 to 1."""
        self.reset()
        self._force = force

    @property
    def has_started(self) -> bool:
        return self._force is not None

    @property
    def time(self) -> float:
        return self.data.time

    def advance_frame(self) -> None:
        if self._force is not None and not self._launched and self.time >= LAUNCH_DELAY:
            self._launch(self._force)
        self._update_push()
        self._update_charge()
        if self._frame % FRAMES_PER_ACTION == 0:
            self._control_humans()
        mujoco.mj_step(self.model, self.data, nstep=STEPS_PER_FRAME)
        self._check_physics()
        for human in self.humans:
            human.collect_contacts(FRAME_TIME)
        # Refresh positions and sensors after the last step.
        mujoco.mj_step1(self.model, self.data)
        self._frame += 1

    def body_transforms(self) -> np.ndarray:
        """One row per body: x, y, z and the rotation w, x, y, z."""
        return np.hstack([self.data.xpos[self._body_ids], self.data.xquat[self._body_ids]])

    def joint_speeds(self) -> np.ndarray:
        return np.concatenate([human.joint_speeds for human in self.humans])

    def is_pushing(self) -> bool:
        if not self._launched or self.scenario.push is None:
            return False
        return self.time < self._launch_time + PUSH_TIME

    def _launch(self, force: float) -> None:
        self._launched = True
        self._launch_time = self.time
        self._running = self._runner is not None
        if self.scenario.prop_speed is not None:
            self.data.eq_active[self.model.equality(PROP_HOLD_NAME).id] = 0
            speed = self.scenario.prop_speed.at(force)
            first_speed = self.model.body(PROP_NAME).dofadr[0]
            direction = np.array(self.scenario.prop_direction)
            self.data.qvel[first_speed : first_speed + 3] = speed * direction

    def _update_push(self) -> None:
        chest_force = self.data.xfrc_applied[self.humans[0].chest_id]
        chest_force[:] = 0
        if self.is_pushing():
            strength = self.scenario.push.at(self._force) / PUSH_TIME
            chest_force[:3] = strength * np.array(self.scenario.push_direction)

    def _update_charge(self) -> None:
        """When the runner is near, push its shoulder into the other human."""
        if self._runner is None:
            return
        shoulder_force = self.data.xfrc_applied[self._runner.shoulder_id]
        shoulder_force[:] = 0
        if not self._running:
            return
        way = self._way_to_target()
        distance = np.linalg.norm(way)
        if self._charge_time is None and distance < CHARGE_DISTANCE:
            self._charge_time = self.time
            self._charge_direction = way / distance
        if self._charge_time is None:
            self._running = self.time < self._launch_time + RUN_TIME_LIMIT
            return
        if self.time < self._charge_time + PUSH_TIME:
            strength = self.scenario.charge.at(self._force) / PUSH_TIME
            shoulder_force[:2] = strength * self._charge_direction
        self._running = self.time < self._charge_time + FOLLOW_TIME

    def _way_to_target(self) -> np.ndarray:
        return self.humans[0].position[:2] - self._runner.position[:2]

    def _control_humans(self) -> None:
        if self._has_muscle_rules:
            for human in self.humans:
                human.update_muscles(ACTION_TIME)
        observations = np.stack([human.observe() for human in self.humans])
        prompts = np.stack([self._prompt_for(index) for index in range(len(self.humans))])
        actions = self._ai.act(observations, prompts)
        for human, action in zip(self.humans, actions, strict=True):
            human.apply_action(action)

    def _prompt_for(self, index: int) -> np.ndarray:
        human = self.humans[index]
        if not self._running or human is not self._runner:
            return self._balance_prompt(human)
        if np.linalg.norm(self._way_to_target()) < SHOULDER_DISTANCE:
            return self._ai.prompts["shoulder"]
        run_time = self.time - self._launch_time
        speed_up = np.clip((run_time - WALK_TIME) / SPEED_UP_TIME, 0, 1)
        return self._ai.blend_prompts("walk", "run", self._force * speed_up)

    def _balance_prompt(self, human: Humanoid) -> np.ndarray:
        """Choose the goal: protect, rest, stand up in steps, or stand."""
        if human.is_resting:
            return self._ai.prompts["hands_and_knees"]
        if human.is_rising:
            return self._ai.blend_prompts("crouch", "stand", human.rise_progress)
        if human.must_protect:
            return self._ai.prompts["arms_forward"]
        return self._ai.prompts["stand"]

    def _check_physics(self) -> None:
        if self.data.warning.number.any():
            warning = mujoco.mjtWarning(int(np.flatnonzero(self.data.warning.number)[0]))
            raise UnstablePhysicsError(f"MuJoCo is unstable: {warning.name}")
