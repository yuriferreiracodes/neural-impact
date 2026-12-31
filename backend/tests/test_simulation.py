from math import pi, radians

import mujoco
import numpy as np
import pytest
from humenv.env import HumEnv

from app.ai_model import AiModel
from app.humanoid import Humanoid
from app.muscles import LEG_TONE
from app.scenarios import SCENARIOS, ScenarioId
from app.simulation import FRAME_TIME, T_POSE, Player, Simulation


def run_statuses(simulation: Simulation, seconds: float) -> list[set[str]]:
    seen: list[set[str]] = [set() for _ in simulation.humans]
    while simulation.time < seconds:
        simulation.advance_frame()
        for statuses, human in zip(seen, simulation.humans, strict=True):
            statuses.add(human.status())
    return seen


def body_names(human: Humanoid) -> list[str]:
    return [human._model.body(body_id).name for body_id in human.body_ids]


def test_body_matches_the_ai_model(ai: AiModel) -> None:
    """Our human must feel the same as the human that the model knows."""
    official = HumEnv(render_mode=None)
    simulation = Simulation("push", Player(ai, T_POSE))
    human = simulation.humans[0]
    rng = np.random.default_rng(0)
    pose, speeds = T_POSE.copy(), rng.normal(size=75)
    pose[7:] = rng.uniform(-0.3, 0.3, 69)
    official.set_physics(pose, speeds)
    human.place(pose, (0, 0, 0), yaw=0)
    simulation.data.qvel[:75] = speeds
    mujoco.mj_forward(simulation.model, simulation.data)
    np.testing.assert_allclose(human.observe(), official.get_obs()["proprio"], atol=1e-6)


def test_observation_does_not_change_with_direction_or_floor_height(player: Player) -> None:
    flat = Simulation("push", player).humans[0].observe()
    on_stairs = Simulation("stair_fall", player).humans[0].observe()
    turned = Simulation("human_collision", player)
    turned.humans[1].place(player.rest_pose, (3, 3, 0), yaw=pi / 3)
    mujoco.mj_forward(turned.model, turned.data)
    np.testing.assert_allclose(on_stairs, flat, atol=1e-6)
    np.testing.assert_allclose(turned.humans[1].observe(), flat, atol=1e-6)


@pytest.mark.parametrize("scenario_id", SCENARIOS)
def test_human_stays_balanced_before_the_start(scenario_id: ScenarioId, player: Player) -> None:
    simulation = Simulation(scenario_id, player)
    assert all(seen == {"Balanced"} for seen in run_statuses(simulation, 2))


@pytest.mark.parametrize("scenario_id", SCENARIOS)
def test_human_falls_and_stands_up(scenario_id: ScenarioId, player: Player) -> None:
    simulation = Simulation(scenario_id, player)
    simulation.start(force=0.6)
    assert all("On the ground" in seen for seen in run_statuses(simulation, 15))
    assert all(human.status() == "Balanced" for human in simulation.humans)


@pytest.mark.parametrize("model", ["S-1", "M-1"])
@pytest.mark.parametrize("force", [0.3, 0.6, 1])
def test_red_hits_blue_with_the_shoulder(
    model: str, force: float, players: dict[str, Player]
) -> None:
    simulation = Simulation("human_collision", players[model])
    blue, red = simulation.humans
    blue_start, red_start = blue.position[1], red.position[1]
    simulation.start(force)
    while simulation.charge.hit_time is None:
        simulation.advance_frame()
        assert simulation.time < 4, "The humans did not meet"
    assert blue.position[1] < blue_start - 1  # Both humans walk to the other one.
    assert red.position[1] > red_start + 1
    assert simulation.charge.chest_turn > radians(45)  # The right shoulder is in front.
    side, front, _ = (
        simulation.data.xpos[blue.left_shoulder_id] - simulation.data.xpos[red.right_shoulder_id]
    )
    assert abs(side) < 0.15
    assert abs(front) < 0.2

    run_statuses(simulation, simulation.time + 0.1)
    left, right = simulation.data.xpos[[blue.left_shoulder_id, blue.right_shoulder_id], 1]
    assert left > right + 0.1  # The hit throws blue's left shoulder back.

    assert "On the ground" in run_statuses(simulation, 8)[0]


@pytest.mark.parametrize("model", ["S-1", "M-1"])
@pytest.mark.parametrize("force", [0.6, 1])
def test_red_falls_later_and_softer_than_blue(
    model: str, force: float, players: dict[str, Player]
) -> None:
    simulation = Simulation("human_collision", players[model])
    simulation.start(force)
    heights, fall_times = [], [np.inf, np.inf]
    while simulation.time < 6:
        simulation.advance_frame()
        heights.append([human.position[2] for human in simulation.humans])
        for index, human in enumerate(simulation.humans):
            if human.status() == "On the ground":
                fall_times[index] = min(fall_times[index], simulation.time)
    blue_time, red_time = fall_times
    assert blue_time < red_time < np.inf
    blue_speed, red_speed = -np.diff(heights, axis=0).min(axis=0) / FRAME_TIME
    assert red_speed < blue_speed


@pytest.mark.parametrize("model", ["S-1", "M-1"])
@pytest.mark.parametrize("force", [0.3, 0.6, 1])
def test_red_does_not_fall_on_blue(model: str, force: float, players: dict[str, Player]) -> None:
    simulation = Simulation("human_collision", players[model])
    simulation.start(force)
    while simulation.charge.hit_time is None:
        simulation.advance_frame()
    run_statuses(simulation, simulation.charge.hit_time + 1.5)  # Now both are down.
    blue, red = simulation.humans
    assert np.linalg.norm(red.position[:2] - blue.position[:2]) > 1


def test_force_changes_the_impact(player: Player) -> None:
    lowest_strength = []
    for force in (0, 1):
        simulation = Simulation("ball_impact", player)
        simulation.start(force)
        strengths = []
        while simulation.time < 2:
            simulation.advance_frame()
            strengths.append(simulation.humans[0].strength)
        lowest_strength.append(min(strengths))
    assert lowest_strength[0] > 0.8
    assert lowest_strength[1] < 0.35  # The muscle tone stays.


def test_reset_restores_the_first_state(player: Player) -> None:
    simulation = Simulation("falling_box", player)
    before = simulation.body_transforms()
    simulation.start(force=1)
    run_statuses(simulation, 1.5)
    assert not np.allclose(before, simulation.body_transforms(), atol=0.1)
    simulation.reset()
    np.testing.assert_allclose(simulation.body_transforms(), before)
    assert simulation.humans[0].strength == 1


def test_hit_weakens_near_joints_more(player: Player) -> None:
    human = Simulation("push", player).humans[0]
    names = body_names(human)
    shocks = np.zeros(len(names))
    shocks[names.index("human0_L_Shoulder")] = 0.8
    human.muscles.weaken(shocks)
    strength = dict(zip(names[1:], human.muscles.strength, strict=True))
    assert strength["human0_L_Shoulder"] < 0.3
    assert strength["human0_L_Shoulder"] < strength["human0_Chest"] < strength["human0_L_Knee"]
    assert strength["human0_L_Knee"] > 0.9


def test_hard_hit_leaves_muscle_tone_but_not_in_the_part_that_is_hit(player: Player) -> None:
    human = Simulation("push", player).humans[0]
    names = body_names(human)
    shocks = np.zeros(len(names))
    shocks[names.index("human0_L_Knee")] = 1
    human.muscles.weaken(shocks, body_shock=1)
    strength = dict(zip(names[1:], human.muscles.strength, strict=True))
    assert strength["human0_L_Knee"] < 0.1
    assert strength["human0_R_Knee"] == pytest.approx(LEG_TONE)
    assert strength["human0_Neck"] > strength["human0_R_Elbow"] > strength["human0_R_Knee"]


@pytest.mark.parametrize("model", ["S-1", "M-1"])
@pytest.mark.parametrize(("name", "angle"), [("step_left", 90), ("step_back", 180), ("walk", 0)])
def test_steps_go_to_the_side_where_the_body_falls(
    model: str, name: str, angle: int, players: dict[str, Player]
) -> None:
    simulation = Simulation("push", players[model])
    human = simulation.humans[0]
    simulation._balance_prompt = lambda _: players[model].ai.prompts[name]
    while simulation.time < 1.5:
        simulation.advance_frame()
    # With yaw 0 the human looks to -Y, so its left side is +X.
    x, y, _ = human.position
    walked = np.degrees(np.arctan2(x, -y))
    difference = (walked - angle + 180) % 360 - 180
    assert abs(difference) < 45
    assert np.hypot(x, y) > 1


def test_one_hit_gives_one_try_to_keep_the_balance(player: Player) -> None:
    human = Simulation("push", player).humans[0]
    human._update_stumble(shock=1, seconds=0.1)
    human._data.sensordata[human._chest_speed_address] = 2  # Falls fast.
    assert human.step_amount == 1
    for _ in range(11):
        human._update_stumble(shock=1, seconds=0.1)
    assert human.step_amount == 0


def test_human_rests_and_stands_up_slowly(player: Player) -> None:
    simulation = Simulation("ball_impact", player)
    simulation.start(force=0.6)
    human = simulation.humans[0]
    heights = []
    while simulation.time < 9:
        simulation.advance_frame()
        heights.append(human.position[2])
    low_frames = np.flatnonzero(np.array(heights) < 0.45)
    assert len(low_frames) * FRAME_TIME > 1.5
    after_rest = np.array(heights[low_frames[-1] :])
    rise_time = np.argmax(after_rest > 0.8) * FRAME_TIME
    assert rise_time > 0.4


def test_reading_the_status_changes_nothing(player: Player) -> None:
    results = []
    for reads in (0, 3):
        simulation = Simulation("push", player)
        simulation.start(force=0.6)
        while simulation.time < 3:
            simulation.advance_frame()
            for _ in range(reads):
                simulation.humans[0].status()
        results.append(simulation.body_transforms())
    np.testing.assert_allclose(results[0], results[1], atol=1e-3)
