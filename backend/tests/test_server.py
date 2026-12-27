from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


def test_run_sends_the_new_scene_and_then_frames(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        assert socket.receive_json()["type"] == "scene"
        run = {"type": "run", "model": "S-1", "scenario": "human_collision", "force": 0.5}
        socket.send_json(run)
        message = socket.receive_json()
        while message["type"] != "scene":
            message = socket.receive_json()
        assert message["scenario"] == "human_collision"
        frame = socket.receive_json()
        assert frame["type"] == "frame"
        assert len(frame["bodies"]) == 48
        assert len(frame["humans"]) == 2


def test_bad_message_gives_an_error(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "run", "model": "S-1", "scenario": "push", "force": 7})
        message = socket.receive_json()
        while message["type"] != "error":
            message = socket.receive_json()
        assert "not valid" in message["message"]


def test_reset_plays_the_scenario_again(client: TestClient) -> None:
    def next_frame() -> dict:
        message = socket.receive_json()
        while message["type"] != "frame":
            message = socket.receive_json()
        return message

    def wait_for_impact() -> None:
        while next_frame()["humans"][0]["strength"] > 0.5:
            pass

    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "run", "model": "S-1", "scenario": "ball_impact", "force": 1})
        wait_for_impact()
        socket.send_json({"type": "reset", "force": 1})
        while next_frame()["time"] > 0.5:
            pass
        assert next_frame()["humans"][0]["strength"] == 1
        wait_for_impact()


def test_reset_before_the_first_run_only_waits(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "reset", "force": 1})
        message = socket.receive_json()
        while message["type"] != "frame" or message["time"] < 1.5:
            message = socket.receive_json()
        assert message["humans"][0] == {"status": "Balanced", "strength": 1.0}


def test_each_model_sends_its_result(client: TestClient) -> None:
    with client.websocket_connect("/ws") as socket:
        for model in ("S-1", "M-1"):
            run = {"type": "run", "model": model, "scenario": "push", "force": 0}
            socket.send_json(run)
            message = socket.receive_json()
            while message["type"] != "result":
                message = socket.receive_json()
            assert message["model"] == model
            assert message["recovered"]
            assert not message["fell"]
