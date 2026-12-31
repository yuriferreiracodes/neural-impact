"""Create the prompts of a model: python -m scripts.create_prompts M-1

A prompt tells the AI model what to do. Each model needs its own prompts.

This is not training: the model does not change. We give scores to body states
that Meta published, and the model turns the scores into 256 numbers.
"""

import sys
from multiprocessing import Pool

import h5py
import mujoco
import numpy as np
import torch
from huggingface_hub import HfFileSystem
from humenv.env import HumEnv, make_from_name

from app.ai_model import MODELS, load_pretrained, prompts_file, repository

SAMPLE_COUNT = 40_000
BATCH_SIZE = 2_000
WORKER_COUNT = 3

# HumEnv task names. For walking: move-ego-<angle in degrees>-<speed in m/s>.
TASKS = {
    "stand": "move-ego-0-0",
    "arms_forward": "raisearms-m-m",
    "hands_and_knees": "crawl-0.4-0-d",
    "crouch": "crouch-0",
    "walk": "move-ego-0-2",
    # Steps to keep the balance. "walk" is the step to the front.
    "step_left": "move-ego-90-2",
    "step_back": "move-ego-180-2",
    "step_right": "move-ego--90-2",
}


def read_samples(name: str) -> dict[str, np.ndarray]:
    path = f"{repository(name)}@{MODELS[name]}/data/buffer_inference_500000.hdf5"
    columns = ["next_qpos", "next_qvel", "action", "next_observation"]
    with HfFileSystem().open(path, "rb", block_size=2**22) as remote, h5py.File(remote) as file:
        return {column: file[column][:SAMPLE_COUNT] for column in columns}


def score_batch(batch: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[list[float]]:
    model = HumEnv(render_mode=None).model
    data = mujoco.MjData(model)
    tasks = [make_from_name(name) for name in TASKS.values()]
    scores = []
    for position, speed, action in zip(*batch, strict=True):
        data.qpos[:], data.qvel[:], data.ctrl[:] = position, speed, action
        mujoco.mj_forward(model, data)
        scores.append([task.compute(model, data) for task in tasks])
    return scores


def create_prompts(name: str) -> None:
    samples = read_samples(name)
    columns = [samples[name] for name in ("next_qpos", "next_qvel", "action")]
    batches = [
        tuple(column[start : start + BATCH_SIZE] for column in columns)
        for start in range(0, SAMPLE_COUNT, BATCH_SIZE)
    ]
    with Pool(WORKER_COUNT) as pool:
        scores = torch.tensor(np.concatenate(pool.map(score_batch, batches)), dtype=torch.float32)
    observations = torch.tensor(samples["next_observation"])
    model = load_pretrained(name, "cpu")
    prompts = {
        task: model.reward_wr_inference(observations, scores[:, [index]])[0].numpy()
        for index, task in enumerate(TASKS)
    }
    np.savez(prompts_file(name), **prompts)
    print(f"Saved {len(prompts)} prompts for {name}")


if __name__ == "__main__":
    for model_name in sys.argv[1:]:
        create_prompts(model_name)
