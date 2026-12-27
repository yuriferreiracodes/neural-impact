"""The pre-trained AI model (Meta Motivo). It is only used here, never trained."""

from pathlib import Path

import numpy as np
import torch
from metamotivo.fb_cpr.huggingface import FBcprModel

MODEL_ID = "facebook/metamotivo-S-1"
MODEL_REVISION = "24028c566016c909546124518d4927f0d39c4266"
PROMPTS_FILE = Path(__file__).parent / "prompts.npz"
# There is one walk prompt and one run prompt for each angle, in degrees. Left is positive.
RUN_ANGLES = (-90, -45, -20, 0, 20, 45, 90)


def load_pretrained(device: str) -> FBcprModel:
    model = FBcprModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    return model.to(device)


class AiModel:
    """Reads body states and returns muscle actions.

    A prompt is a list of 256 numbers. It tells the model what to do,
    for example "stand" or "run". See scripts/create_prompts.py.
    """

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = load_pretrained(self.device)
        with np.load(PROMPTS_FILE) as prompts:
            self.prompts = {name: prompts[name] for name in prompts.files}

    def act(self, observations: np.ndarray, prompts: np.ndarray) -> np.ndarray:
        """One row per human in, one row of 69 actions per human out."""
        observation_batch = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        prompt_batch = torch.as_tensor(prompts, dtype=torch.float32, device=self.device)
        return self._model.act(observation_batch, prompt_batch).cpu().numpy()

    def blend_prompts(self, first: str, second: str, amount: float) -> np.ndarray:
        """Mix two prompts. Amount 0 is the first one, amount 1 is the second one."""
        mixed = (1 - amount) * self.prompts[first] + amount * self.prompts[second]
        return mixed * np.sqrt(mixed.size) / np.linalg.norm(mixed)
