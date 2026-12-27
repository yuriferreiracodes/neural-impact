"""The web server: one WebSocket connection has one simulation."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import get_args

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.ai_model import AiModel, AppModelName
from app.messages import client_message_adapter
from app.runner import Player, SimulationRunner
from app.simulation import find_rest_pose

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_SESSIONS = 4
TRY_AGAIN_LATER = 1013


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    models = {name: AiModel(name) for name in get_args(AppModelName)}
    app.state.players = {name: Player(ai, find_rest_pose(ai)) for name, ai in models.items()}
    app.state.session_count = 0
    logger.info("The AI models are ready: %s", ", ".join(models))
    yield


app = FastAPI(title="Neural Impact", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"} | {name: ai.device for name, (ai, _) in app.state.players.items()}


class Outbox:
    """Moves messages from the simulation thread to the event loop.

    It keeps only the newest frame. A slow browser skips frames and has no delay.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._ready = asyncio.Event()
        self._important: list[dict] = []
        self._frame: dict | None = None

    def put_from_thread(self, message: dict) -> None:
        self._loop.call_soon_threadsafe(self._put, message)

    def _put(self, message: dict) -> None:
        if message["type"] == "frame":
            self._frame = message
        else:
            self._important.append(message)
            self._frame = None  # An old frame does not match a new scene.
        self._ready.set()

    async def send_all(self, websocket: WebSocket) -> None:
        while True:
            await self._ready.wait()
            self._ready.clear()
            messages, self._important = self._important, []
            if self._frame is not None:
                messages.append(self._frame)
                self._frame = None
            for message in messages:
                await websocket.send_json(message)


async def receive_all(websocket: WebSocket, runner: SimulationRunner) -> None:
    while True:
        text = await websocket.receive_text()
        try:
            runner.handle(client_message_adapter.validate_json(text))
        except ValidationError as error:
            logger.warning("Bad message from the browser: %s", error)
            await websocket.send_json({"type": "error", "message": "The message is not valid."})


@app.websocket("/ws")
async def simulate(websocket: WebSocket) -> None:
    await websocket.accept()
    state = websocket.app.state
    if state.session_count >= MAX_SESSIONS:
        await websocket.close(TRY_AGAIN_LATER, "Too many open simulations")
        return
    state.session_count += 1
    outbox = Outbox()
    runner = SimulationRunner(state.players, outbox.put_from_thread)
    runner.start()
    sender = asyncio.create_task(outbox.send_all(websocket))
    try:
        await receive_all(websocket, runner)
    except WebSocketDisconnect:
        logger.info("The browser closed the connection")
    finally:
        sender.cancel()
        runner.stop()  # Fast: it only waits for the end of one frame.
        state.session_count -= 1
