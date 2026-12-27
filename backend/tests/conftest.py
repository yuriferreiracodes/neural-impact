import numpy as np
import pytest

from app.ai_model import AiModel
from app.simulation import find_rest_pose


@pytest.fixture(scope="session")
def ai() -> AiModel:
    return AiModel()


@pytest.fixture(scope="session")
def rest_pose(ai: AiModel) -> np.ndarray:
    return find_rest_pose(ai)
