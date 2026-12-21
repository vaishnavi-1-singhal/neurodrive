# NeuroDrive: Custom Car Environment, Evolution Strategy and PPO

A custom Gymnasium environment (2D car on a closed-loop track) with a random-agent baseline, a hill-climbing agent, a hand-written Evolution Strategy (ES) and PPO (Stable-Baselines3).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install gymnasium numpy torch stable-baselines3 matplotlib
```

## Files

| File | Purpose |
|---|---|
| `car_env.py` | Custom Gymnasium environment |
| `common_task.py` | Random agent (10 episodes) and hill-climbing agent, plus reward plot |
| `role1_ml_new.py` | PyTorch policy, hand-written ES, PPO, ES vs PPO comparison, bonus |
| `hill_climbing.webp` | Hill-climbing reward vs iteration |
| `es_vs_ppo_new.webp` | ES vs PPO training curves (mean ± std over 5 seeds) |
| `bonus_es_init_new.webp` | Bonus: PPO from scratch vs PPO initialised from ES |
| `es_policy_new.pt` | Saved ES policy weights (PyTorch state dict) |
| `ppo_scratch_new.zip`, `ppo_pretrained_new.zip` | Saved PPO models (seed 0) |

## How to run

```bash
python common_task.py
python role1_ml_new.py 150000 5
```

The second command runs 150,000 environment steps per method across 5 seeds.

## Environment (`car_env.py`)

- **Track:** Closed loop (wavy ellipse), road half-width 3.0, centerline of 240 points.
- **Car:** Kinematic bicycle model (wheelbase 2.0, max steering 30 degrees, throttle acceleration, speed-proportional drag, speed clipped to 0–12).
- **Observation (7 values):** 5 ray-sensor distances (at -60, -30, 0, +30, +60 degrees, normalised by max range 25), current speed, previous steering value. Rays use exact ray-segment intersection against the road edges.
- **Action (continuous, 2 values in [-1, 1]):** Steering, throttle.
- **Reward:** Progress along the track (change in nearest centerline point, wrapped at the loop seam), -0.01 per step, and -10 with episode termination for leaving the road. An episode is truncated after 500 steps or one full lap.
- **Resets:** `reset(seed=...)` seeds the environment's random generator, which sets a small lateral offset and heading jitter at the start line. The same seed always gives the same start (checked in `common_task.py`).

## Results

### Common task

- Random agent, 10 episodes: average reward **-6.45**, average episode length **176.6** steps.
- Hill climbing (linear policy, 150 iterations): best reward improved from **-5.0 to 128.0** (`hill_climbing.webp`).

### Role 1: ES vs PPO

Policy: PyTorch MLP, 7 inputs, two hidden layers of 16 (tanh), 2 outputs (tanh), i.e. steering and throttle in [-1, 1].

**ES (written by hand):** Population of 20 weight perturbations (antithetic pairs), each evaluated by rollouts, rank-normalised fitness, weighted update of the weights, repeated for N generations.

**PPO:** Stable-Baselines3.

Setup: 150,000 environment steps per method, 5 seeds, results are mean ± std. The random agent scores about -6.5.

| Method | Training time (s) | Final reward | Steps to reward >= 100 |
|---|---:|---:|---:|
| ES | 20 ± 1 | 127.7 ± 0.2 | ~85k |
| PPO (scratch) | 56 ± 4 | 127.8 ± 0.0 | ~39k |
| ES -> PPO | 53 ± 1 (plus ~20 for the ES stage) | 127.8 ± 0.1 | ~7k |

Learning curves: `es_vs_ppo_new.webp`.

### Observations

- All three methods solve the track. A reward of about 127.8 corresponds to completing one full lap, which is the maximum under the lap-completion cutoff, so final rewards are saturated and do not separate the methods.
- PPO needs fewer environment steps than ES to reach reward 100 (about 39k vs 85k). ES is faster in wall-clock time (20 s vs 56 s) because it needs no gradient computation, and it varies more from seed to seed.
- ES -> PPO reaches reward 100 almost immediately because it starts from an ES policy that already solves the track.

### Bonus: PPO initialised from the best ES policy

At a small budget of 30,000 steps (5 seeds), the final training reward was **125.6** for ES -> PPO against **62.7** for PPO from scratch (`bonus_es_init_new.webp`). The ES initialisation gives a clear head start. At the full 150,000-step budget both reach the same final reward.

## Notes and limitations

- The ES -> PPO advantage does not include the cost of the ES stage (about 20 s and about 85k steps), so it is a head start rather than a free improvement.
- "Steps to reward >= 100" is approximate: ES curves use evaluation rewards on fixed seeds, PPO curves use mean training-episode reward.
- Leaving the road and hitting a wall are treated as the same event.
- The reward is capped by the one-lap cutoff, so harder tracks or longer episodes would be needed to separate the methods on final reward.
