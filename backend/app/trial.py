"""Watches one scenario and measures how well the AI model reacts."""

from dataclasses import dataclass

import numpy as np

from app.simulation import FRAME_TIME, Simulation

MINIMUM_TIME = 5.0  # All impacts happen before this time.
CALM_TIME = 1.5
TIME_LIMIT = 20.0


@dataclass(frozen=True)
class TrialResult:
    fell: bool
    recovered: bool
    recovery_seconds: float  # From the first loss of balance to the last one.
    shake: float  # Mean change of the joint speeds, in rad/s².


class Trial:
    def __init__(self, simulation: Simulation) -> None:
        self._simulation = simulation
        self._fell = False
        self._first_unstable: float | None = None
        self._last_unstable = 0.0
        self._joint_speeds = simulation.joint_speeds()
        self._shakes: list[float] = []

    def update(self) -> TrialResult | None:
        """Call it after each frame. It returns the result when the trial ends."""
        now = self._simulation.time
        statuses = {human.status() for human in self._simulation.humans}
        self._fell |= "On the ground" in statuses
        if statuses != {"Balanced"}:
            self._first_unstable = self._first_unstable or now
            self._last_unstable = now
        self._measure_shake()

        is_calm = now > MINIMUM_TIME and now - self._last_unstable > CALM_TIME
        if not is_calm and now < TIME_LIMIT:
            return None
        return TrialResult(
            fell=self._fell,
            recovered=is_calm,
            recovery_seconds=self._last_unstable - (self._first_unstable or 0.0),
            shake=float(np.mean(self._shakes)),
        )

    def _measure_shake(self) -> None:
        speeds = self._simulation.joint_speeds()
        self._shakes.append(float(np.abs(speeds - self._joint_speeds).mean()) / FRAME_TIME)
        self._joint_speeds = speeds
