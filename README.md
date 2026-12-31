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

The first build is slow. It downloads PyTorch and the AI models.

## Scenarios

| Button | What happens |
| --- | --- |
| Falling Box | A 35 kg box falls on the human |
| Human Collision | The humans walk to each other. The red one hits the blue one's left shoulder with its right shoulder. Both fall, but blue takes the stronger hit |
| Push | A force pushes the chest |
| Stair Fall | A push at the top of the stairs |
| Ball Impact | A 12 kg ball hits the human |
| Wrecking Ball | A 22 kg ball on a cable swings from the side |
| Rolling Log | A 90 kg log hits the legs |

Drag to turn the camera and scroll to zoom. **Impact force** is used the next time you press a scenario button. **Slow motion** is 5 times slower. The reset button (or the **R** key) plays the last scenario again from zero, with the current force.

## How a Human Falls

The idea comes from Euphoria: a falling human is not a bag. It tries to save itself.

1. **Hit:** the part that is hit goes limp. The other muscles keep some tone: a lot in the neck, less in the legs.
2. **Stumble:** for one second, the human steps to the side where it falls. After a small hit, this can save it.
3. **Protect:** if this is not enough, the arms go forward to catch the fall.
4. **Rest and stand up:** after a harder hit, the rest is longer.

The AI still chooses the movements. Our rules choose the goal and the muscle strength.

## Compare AI Models

Choose the model at the top left. The scenario plays again, and each model shows its result for the same scenario and force:

- **Fell, up in 4.1 s:** time from the first loss of balance to the last one.
- **Shake:** how fast the joints change speed, in rad/s². Lower is smoother.

### Does a bigger model react better?

Every model played 6 scenarios at 11 force levels: 66 tests. We did it with our muscle rules (the app) and without them (only the AI). S-1 to S-5 are the same small model, trained with different random seeds.

| Model | Falls, with rules | Falls, only AI | Recovery, with rules | Shake, with rules | Shake, only AI |
| --- | --- | --- | --- | --- | --- |
| **M-1 (288M)** | 41 | **9** | 4.3 s | 10 | 15 |
| **S-1 (25M)** | 46 | 12 | 4.4 s | 9 | 12 |
| S-2 | 40 | 11 | 3.9 s | 8 | 12 |
| S-3 | 44 | 11 | 5.1 s | 9 | 12 |
| S-4 | 41 | 14 | 4.1 s | 8 | 11 |
| S-5 | 44 | 12 | 4.2 s | 8 | 12 |

- All models stood up after every fall.
- Only AI: M-1 fell a little less, but it shakes more.
- With our rules, M-1 is not better than the small models. The rules decide more than the model size.
- On an RTX 4060 laptop GPU, one action takes about 0.7 ms with S-1 and 1.7 ms with M-1.

Human Collision is not in the study. Helper forces keep the humans on their lines, turn the red one's chest, and make the hit stronger. This is not a fair test.

Be careful: there is only one big model, and the difference is small. We also made the muscle rules with S-1.

## Stack

| Part | Technology |
| --- | --- |
| Frontend | React, TypeScript, Three.js |
| Backend | Python, FastAPI |
| Physics | MuJoCo |
| AI | Meta Motivo S-1 and M-1 (pre-trained) |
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

The files in `backend/app/prompts` were made with data from Meta Motivo.
