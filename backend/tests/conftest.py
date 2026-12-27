import pytest

from app.ai_model import AiModel
from app.simulation import Player, create_player


@pytest.fixture(scope="session")
def players() -> dict[str, Player]:
    return {name: create_player(AiModel(name)) for name in ("S-1", "M-1")}


@pytest.fixture
def player(players: dict[str, Player]) -> Player:
    return players["S-1"]


@pytest.fixture
def ai(player: Player) -> AiModel:
    return player.ai
