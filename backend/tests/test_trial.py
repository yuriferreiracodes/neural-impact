from types import SimpleNamespace

import numpy as np
import pytest

from app.trial import CALM_TIME, MINIMUM_TIME, TIME_LIMIT, Trial, TrialResult

FRAME = 0.1


def play(status_at: dict[float, str]) -> TrialResult:
    """Run a trial with fake statuses. Each one starts at the given second."""
    human = SimpleNamespace(status=lambda: status)
    simulation = SimpleNamespace(
        time=0.0,
        humans=[human],
        joint_speeds=lambda: np.zeros(3),
    )
    trial = Trial(simulation)
    result = None
    while result is None:
        simulation.time += FRAME
        status = [name for start, name in status_at.items() if start <= simulation.time][-1]
        result = trial.update()
    assert simulation.time <= TIME_LIMIT + FRAME
    return result


def test_human_that_never_moves_does_not_fall() -> None:
    result = play({0: "Balanced"})
    assert (result.fell, result.recovered, result.recovery_seconds) == (False, True, 0)


def test_recovery_goes_from_the_first_problem_to_the_last() -> None:
    result = play({0: "Balanced", 1: "Losing balance", 2: "On the ground", 6: "Balanced"})
    assert result.fell
    assert result.recovered
    assert result.recovery_seconds == pytest.approx(5, abs=2 * FRAME)


def test_human_that_stays_down_does_not_recover() -> None:
    result = play({0: "Balanced", 1: "On the ground"})
    assert result.fell
    assert not result.recovered


def test_second_fall_is_part_of_the_same_recovery() -> None:
    calm = MINIMUM_TIME - CALM_TIME / 2
    result = play({0: "On the ground", 3: "Balanced", calm: "On the ground", 8: "Balanced"})
    assert result.recovery_seconds == pytest.approx(8, abs=2 * FRAME)
