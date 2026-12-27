"""The pre-trained AI model (Meta Motivo). It is only used here, never trained."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from metamotivo.fb_cpr.huggingface import FBcprModel

# Model name and pinned version on Hugging Face.
MODELS = {
    "S-1": "24028c566016c909546124518d4927f0d39c4266",
    "S-2": "4d5e1a5e04e5de6f80f2697bd311220358081eeb",
    "S-3": "21a6e006dcbd0211b3f4dd7b4384c7ede96e5dd6",
    "S-4": "ede8ccec3dc1b28a2b2bcd209934ddad28f08b9f",
    "S-5": "0bbca73bada80412bd202bed8d473658e257b83c",
    "M-1": "6c2166638c1764489e55ca25bf323bf951963a2c",
}
# The app uses these two. The others are only for scripts/compare_models.py.
AppModelName = Literal["S-1", "M-1"]
# No model runs perfectly straight. With this first turn, in degrees, a runner reaches the
# other human. We found the angles by testing. Left is positive.
RUN_TURNS: dict[str, float] = {"S-1": -3, "M-1": 15}


def repository(name: str) -> str:
    return f"facebook/metamotivo-{name}"


def prompts_file(name: str) -> Path:
    return Path(__file__).parent / "prompts" / f"{name}.npz"


def load_pretrained(name: str, device: str) -> FBcprModel:
    model = FBcprModel.from_pretrained(repository(name), revision=MODELS[name])
    return model.to(device)


class AiModel:
    """Reads body states and returns muscle actions.

    A prompt is a list of 256 numbers. It tells the model what to do,
    for example "stand" or "run". See scripts/create_prompts.py.
    """

    def __init__(self, name: str, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.run_turn = RUN_TURNS.get(name, 0)
        self._model = load_pretrained(name, self.device)
        with np.load(prompts_file(name)) as prompts:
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
