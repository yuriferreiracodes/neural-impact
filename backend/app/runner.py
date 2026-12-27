"""Runs a simulation in its own thread, so it never blocks the FastAPI event loop."""

import logging
import threading
import time
from collections.abc import Callable
from queue import Empty, SimpleQueue

import numpy as np

from app.ai_model import AiModel
from app.messages import ClientMessage, ResetMessage, RunMessage, SlowMotionMessage
from app.scenarios import ScenarioId
from app.scene import describe_bodies, describe_shapes
from app.simulation import FRAME_TIME, Simulation

logger = logging.getLogger(__name__)

FIRST_SCENARIO: ScenarioId = "falling_box"
SLOW_MOTION_FACTOR = 5
MAX_DELAY = 0.25


class SimulationRunner:
    """Send is called from the simulation thread with each new message."""

    def __init__(self, ai: AiModel, rest_pose: np.ndarray, send: Callable[[dict], None]) -> None:
        self._ai = ai
        self._rest_pose = rest_pose
        self._send = send
        self._messages: SimpleQueue[ClientMessage] = SimpleQueue()
        self._stopped = threading.Event()
        self._slow_motion = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Wait for the thread, so it cannot send after the connection ends."""
        self._stopped.set()
        self._thread.join()

    def handle(self, message: ClientMessage) -> None:
        self._messages.put(message)

    def _run(self) -> None:
        try:
            self._load_scenario(FIRST_SCENARIO)
            self._loop()
        except Exception:
            logger.exception("The simulation stopped")
            self._send({"type": "error", "message": "The simulation stopped. Reload the page."})

    def _loop(self) -> None:
        next_frame = time.perf_counter()
        while not self._stopped.is_set():
            self._read_messages()
            self._simulation.advance_frame()
            self._send(self._frame_message())
            next_frame += FRAME_TIME * (SLOW_MOTION_FACTOR if self._slow_motion else 1)
            delay = next_frame - time.perf_counter()
            if delay > 0:
                self._stopped.wait(delay)
            elif delay < -MAX_DELAY:  # Too slow: continue from now, do not rush.
                next_frame = time.perf_counter()

    def _read_messages(self) -> None:
        while True:
            try:
                message = self._messages.get_nowait()
            except Empty:
                return
            match message:
                case RunMessage():
                    if message.scenario != self._scenario_id:
                        self._load_scenario(message.scenario)
                    self._simulation.start(message.force)
                case ResetMessage() if self._simulation.has_started:
                    self._simulation.start(message.force)
                case ResetMessage():
                    self._simulation.reset()
                case SlowMotionMessage():
                    self._slow_motion = message.enabled

    def _load_scenario(self, scenario_id: ScenarioId) -> None:
        self._scenario_id = scenario_id
        self._simulation = Simulation(scenario_id, self._ai, self._rest_pose)
        self._send(
            {
                "type": "scene",
                "scenario": scenario_id,
                "bodies": describe_bodies(self._simulation.model),
                "shapes": describe_shapes(self._simulation.model),
            }
        )

    def _frame_message(self) -> dict:
        simulation = self._simulation
        return {
            "type": "frame",
            "time": round(simulation.time, 3),
            "bodies": simulation.body_transforms().round(4).tolist(),
            "humans": [
                {"status": human.status(), "strength": round(human.strength, 2)}
                for human in simulation.humans
            ],
            "pushing": simulation.is_pushing(),
        }
