"""Compare AI models: python -m scripts.compare_models S-1 M-1

Each model plays every scenario at 11 force levels, with and without our muscle rules.
Human Collision is not here: helper forces guide the red human, so it is not only the AI.
"""

import sys
from itertools import product

import numpy as np

from app.ai_model import AiModel
from app.scenarios import SCENARIOS
from app.simulation import Simulation, create_player
from app.trial import Trial, TrialResult

FORCES = np.linspace(0, 1, 11)
FAIR_SCENARIOS = [name for name, scenario in SCENARIOS.items() if scenario.charge is None]


def run_trial(simulation: Simulation, force: float) -> TrialResult:
    simulation.start(force)
    trial = Trial(simulation)
    result = None
    while result is None:
        simulation.advance_frame()
        result = trial.update()
    return result


def print_row(name: str, has_muscle_rules: bool, results: list[TrialResult]) -> None:
    falls = [result for result in results if result.fell]
    recovery = [result.recovery_seconds for result in falls if result.recovered]
    cells = [
        name,
        "on" if has_muscle_rules else "off",
        f"{len(falls)}/{len(results)}",
        f"{len(recovery)}/{len(falls)}",
        f"{np.median(recovery):.1f} s" if recovery else "-",
        f"{np.mean([result.shake for result in results]):.0f}",
    ]
    print(f"| {' | '.join(cells)} |", flush=True)


def main() -> None:
    print("| Model | Muscle rules | Falls | Stands up | Median recovery | Shake |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name in sys.argv[1:]:
        player = create_player(AiModel(name))
        for has_muscle_rules in (True, False):
            results = [
                run_trial(Simulation(scenario, player, has_muscle_rules), force)
                for scenario, force in product(FAIR_SCENARIOS, FORCES)
            ]
            print_row(name, has_muscle_rules, results)


if __name__ == "__main__":
    main()
