# Neural Impact

![A blue mannequin falls down the stairs in the Stair Fall scenario](docs/stair-fall.png)

An AI-powered 3D simulation. Human characters collide, lose balance, fall, react to impacts, and stand up again.

The idea comes from realistic physics systems such as Euphoria.

> **Status:** working MVP.

## Goal

Learn Python, AI Engineering, and real-time physics simulation.

## Run

You need Docker and an NVIDIA GPU. No GPU? Remove the `deploy` block in `compose.yaml`.

```bash
docker compose up -d --build --wait
```

- App: http://localhost:5180
- Backend health: http://localhost:8010/health

The first build is slow. It downloads PyTorch and the AI model.

## Scenarios

| Button | What happens |
| --- | --- |
| Falling Box | A 35 kg box falls on the human |
| Human Collision | Two humans run into each other |
| Push | A force pushes the chest |
| Stair Fall | A push at the top of the stairs |
| Ball Impact | A 12 kg ball hits the human |
| Wrecking Ball | A 22 kg ball on a cable swings from the side |
| Rolling Log | A 90 kg log hits the legs |

Drag to turn the camera and scroll to zoom. **Impact force** is used the next time you press a scenario button. **Slow motion** is 5 times slower. **Reset** plays the last scenario again from zero, with the current force.

## Stack

| Part | Technology |
| --- | --- |
| Frontend | React, TypeScript, Three.js |
| Backend | Python, FastAPI |
| Physics | MuJoCo |
| AI | Meta Motivo S-1 (pre-trained) |
| Inference | PyTorch |
| Real-time communication | WebSocket |

## How It Works

```text
Browser (React + Three.js)
   |  ^
   |  |  WebSocket: user actions go in, body positions come out
   v  |
Backend (FastAPI)
   |
   v
Simulation loop: MuJoCo <-> AI model
```

1. MuJoCo gives the state of the body.
2. The AI model reads the state and chooses the next action.
3. MuJoCo applies the action and moves the body.
4. The backend sends the new positions to the browser.
5. Three.js draws the characters.

There are no recorded animations. The AI gets a prompt such as "stand" or "run" and moves 69 joints, 30 times per second.

After a hard hit:

1. The muscles near the hit get weak. Far muscles stay strong.
2. The AI puts the arms forward to protect the body.
3. The human rests on the ground for a moment.
4. The strength comes back and the AI stands up in steps: crouch, then stand.

The browser draws a mannequin over the physics bodies.

## License Note

[Meta Motivo](https://github.com/facebookresearch/metamotivo) and [HumEnv](https://github.com/facebookresearch/humenv) use CC BY-NC 4.0. You cannot use them in a commercial product.

`backend/app/prompts.npz` was made with data from Meta Motivo.
