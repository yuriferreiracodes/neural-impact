# CLAUDE.md

Neural Impact is a 3D simulation where AI-controlled humans collide, fall, and stand up again. See `README.md` for the stack and the data flow.

**Status:** working MVP with seven scenarios.

## Main Rules

- Use simple English (A1) in docs, comments, and commits.
- Keep the architecture simple. Do not add tools or layers we do not need now.
- Use a pre-trained AI model. Do not train or fine-tune a model.
- Keep documentation short.
- This is a learning project. Explain new Python, AI, and physics ideas in a few words.

## Architecture

- The backend owns the simulation. The frontend only draws it and sends user actions.
- Keep physics, AI inference, and WebSocket code in separate modules.
- The physics loop must not block the FastAPI event loop.
- Physics and rendering can run at different speeds. Do not send every physics step to the browser.
- The model must match the MuJoCo body: same joints, same input, same output. Check this before you choose a model.
- MuJoCo uses Z as up. Three.js uses Y as up. Convert in one place only.

## Code

- Use clear names and small functions.
- Python: use type hints.
- TypeScript: use strict mode. Do not use `any`.
- Do not hide errors.
- Write tests for important logic.

## Decisions

- AI models: Meta Motivo S-1 (small) and M-1 (big). Same body, same input, same output. License: CC BY-NC 4.0 (no commercial use).
- Body: the HumEnv humanoid. The models were trained with it, so do not change it.
- Inference: PyTorch on the GPU.
- Everything runs in Docker.
- Our own rules limit the muscles after a hit: strength, damping, and rest time (`backend/app/muscles.py`, `backend/app/humanoid.py`). We also choose the AI prompt for each moment (`backend/app/simulation.py`). The AI still chooses every action, with one exception: in Human Collision, we hold the red human's right arm down before the hit.
- Reflexes, like in Euphoria: after a hit, the human keeps some muscle tone, takes steps to where it falls, and then protects itself. Only the part that is hit goes limp.
- Human Collision uses helper forces for the shoulder hit (`backend/app/charge.py`). The AI walks and keeps the balance.
- The mannequin is only visual (`frontend/src/mannequin.ts`). The physics uses the HumEnv shapes.

## Commands

```bash
docker compose up -d --build --wait                     # run
docker compose exec backend pytest                      # test
docker compose exec backend ruff check .                # lint
docker compose exec backend ruff format --check .       # format
docker compose logs -f backend                          # logs
```

The frontend build also checks the TypeScript types.

To create the AI prompts of a model again (needs internet):

```bash
docker compose run --rm -e HF_HUB_OFFLINE=0 -v ./backend/app:/app/app backend python -m scripts.create_prompts M-1
```

To compare models (about 4 minutes for each one, needs internet):

```bash
docker compose run --rm -e HF_HUB_OFFLINE=0 backend python -m scripts.compare_models S-1 M-1
```
