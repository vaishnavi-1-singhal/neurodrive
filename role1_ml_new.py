"""Role 1: PyTorch policy, hand-written Evolution Strategy, PPO (SB3), comparison + bonus."""
import time, sys, numpy as np, torch, torch.nn as nn, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from car_env import CarTrackEnv

torch.set_num_threads(1)
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 150_000   # env steps per method
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
BONUS_BUDGET = max(BUDGET // 5, 2048)                          # small budget for the ES->PPO head-start test
THRESH = 100.0                                                 # 'solved' reward for steps-to-solve


class Policy(nn.Module):
    """obs (7) -> [steer, throttle] in [-1, 1]."""
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 2), nn.Tanh())
    def forward(self, x): return self.net(x)
    def act(self, obs):
        with torch.no_grad(): return self(torch.as_tensor(obs, dtype=torch.float32)).numpy()


def get_flat(m): return torch.cat([p.data.flatten() for p in m.parameters()]).clone()
def set_flat(m, v):
    i = 0
    for p in m.parameters():
        n = p.numel(); p.data.copy_(v[i:i + n].view_as(p)); i += n


def rollout(env, policy, seed):
    obs, _ = env.reset(seed=seed); tot, n, done = 0.0, 0, False
    while not done:
        obs, r, te, tr, _ = env.step(policy.act(obs)); tot += r; n += 1; done = te or tr
    return tot, n


def evolution_strategy(env, budget, pop=20, sigma=0.1, lr=0.05, eval_seeds=(0, 1), init=None, log=None):
    """OpenAI-style ES: perturb weights, evaluate, rank-normalise fitness, weighted update."""
    pol = init or Policy(); theta = get_flat(pol); steps = 0; curve = []; gen = 0
    best_theta, best_f = theta.clone(), -np.inf; t0 = time.time()
    while steps < budget:
        eps = torch.randn(pop, theta.numel()); fits = np.zeros(pop)
        for k in range(pop):                                    # antithetic pairs: +eps, -eps
            sign = 1 if k % 2 == 0 else -1
            set_flat(pol, theta + sign * sigma * eps[k // 2 * 2])
            rs = [rollout(env, pol, s) for s in eval_seeds]
            fits[k] = np.mean([r for r, _ in rs]); steps += sum(n for _, n in rs)
        # rank-based fitness shaping
        ranks = fits.argsort().argsort() / (pop - 1) - 0.5
        grad = torch.zeros_like(theta)
        for k in range(0, pop, 2):
            grad += (ranks[k] - ranks[k + 1]) * eps[k]
        theta = theta + lr / (pop * sigma) * grad * 2
        gen += 1
        set_flat(pol, theta); f = np.mean([rollout(env, pol, s)[0] for s in (100, 101, 102)])
        if f > best_f: best_f, best_theta = f, theta.clone()
        curve.append((steps, f)); print(f"[ES] gen {gen:3d} steps {steps:7d} reward {f:7.1f}", flush=True) if gen % 5 == 0 else None
    set_flat(pol, best_theta)
    return pol, np.array(curve), time.time() - t0


class CurveCB(BaseCallback):
    """Logs mean episode reward vs. env steps during PPO training."""
    def __init__(self): super().__init__(); self.curve = []
    def _on_rollout_end(self):
        buf = self.model.ep_info_buffer
        if len(buf): self.curve.append((self.num_timesteps, np.mean([e["r"] for e in buf])))
    def _on_step(self): return True


def sb3_from_policy(env, pol, seed=0):
    """PPO model whose actor mean is initialised from the ES policy (bonus)."""
    model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=[16, 16], vf=[64, 64]), activation_fn=nn.Tanh),
                n_steps=1024, batch_size=128, seed=seed, verbose=0)
    lin = [m for m in pol.net if isinstance(m, nn.Linear)]
    tgt = [model.policy.mlp_extractor.policy_net[0], model.policy.mlp_extractor.policy_net[2], model.policy.action_net]
    for s, d in zip(lin, tgt): d.weight.data.copy_(s.weight.data); d.bias.data.copy_(s.bias.data)
    model.policy.log_std.data.fill_(-1.0)     # moderate exploration around ES mean
    return model


def train_ppo(env, budget, model=None, seed=0):
    model = model or PPO("MlpPolicy", env, n_steps=1024, batch_size=128, seed=seed, verbose=0)
    cb = CurveCB(); t0 = time.time(); model.learn(budget, callback=cb)
    return model, np.array(cb.curve), time.time() - t0


def evaluate_sb3(model, env, seeds=range(200, 210)):
    return np.mean([rollout(env, type("P", (), {"act": lambda s, o: model.predict(o, deterministic=True)[0]})(), s)[0] for s in seeds])



def steps_to_solve(curve, thresh=THRESH):
    """First env-step count at which the curve reaches `thresh` (NaN if never)."""
    hit = np.where(curve[:, 1] >= thresh)[0]
    return curve[hit[0], 0] if len(hit) else np.nan


def on_grid(curve, grid):
    return np.interp(grid, curve[:, 0], curve[:, 1])


def plot_mean(ax, curves, grid, label):
    arr = np.array([on_grid(c, grid) for c in curves]); m, sd = arr.mean(0), arr.std(0)
    ax.plot(grid, m, label=label); ax.fill_between(grid, m - sd, m + sd, alpha=0.2)


if __name__ == "__main__":
    env = CarTrackEnv()
    rng = np.random.default_rng(0)
    rand_avg = np.mean([rollout(env, type("R", (), {"act": lambda s, o: rng.uniform(-1, 1, 2)})(), s)[0] for s in range(10)])
    R = {k: dict(curves=[], times=[], final=[], solve=[]) for k in ["ES", "PPO", "ES->PPO"]}
    bonus = {"PPO": [], "ES->PPO": []}

    for seed in range(N_SEEDS):
        print(f"\n===== SEED {seed} =====", flush=True)
        torch.manual_seed(seed); np.random.seed(seed)
        es_pol, c, t = evolution_strategy(env, BUDGET)
        if seed == 0: torch.save(es_pol.state_dict(), "es_policy_new.pt")
        R["ES"]["curves"].append(c); R["ES"]["times"].append(t)
        R["ES"]["final"].append(np.mean([rollout(env, es_pol, s)[0] for s in range(200, 210)]))

        ppo, c, t = train_ppo(env, BUDGET, seed=seed)
        if seed == 0: ppo.save("ppo_scratch_new")
        R["PPO"]["curves"].append(c); R["PPO"]["times"].append(t); R["PPO"]["final"].append(evaluate_sb3(ppo, env))

        pre, c, t = train_ppo(env, BUDGET, sb3_from_policy(env, es_pol, seed), seed=seed)
        if seed == 0: pre.save("ppo_pretrained_new")
        R["ES->PPO"]["curves"].append(c); R["ES->PPO"]["times"].append(t); R["ES->PPO"]["final"].append(evaluate_sb3(pre, env))

        # bonus: tiny budget, does the ES initialisation give a head start?
        _, c1, _ = train_ppo(env, BONUS_BUDGET, seed=seed)
        _, c2, _ = train_ppo(env, BONUS_BUDGET, sb3_from_policy(env, es_pol, seed), seed=seed)
        bonus["PPO"].append(c1); bonus["ES->PPO"].append(c2)
    for k in R: R[k]["solve"] = [steps_to_solve(c) for c in R[k]["curves"]]

    grid = np.linspace(0, BUDGET, 100)
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in R: plot_mean(ax, R[k]["curves"], grid, f"{k} (mean±std, {N_SEEDS} seeds)")
    ax.axhline(rand_avg, ls="--", c="gray", label=f"random agent ({rand_avg:.1f})")
    ax.set_xlabel("environment steps"); ax.set_ylabel("reward"); ax.set_title("ES vs PPO"); ax.legend()
    fig.savefig("es_vs_ppo_new.png", dpi=120)

    fig, ax = plt.subplots(figsize=(8, 5)); g2 = np.linspace(0, BONUS_BUDGET, 50)
    for k in bonus: plot_mean(ax, bonus[k], g2, f"{k} ({N_SEEDS} seeds)")
    ax.axhline(rand_avg, ls="--", c="gray", label="random agent")
    ax.set_xlabel("environment steps"); ax.set_ylabel("reward"); ax.set_title(f"Bonus: ES init vs scratch ({BONUS_BUDGET} steps)"); ax.legend()
    fig.savefig("bonus_es_init_new.png", dpi=120)

    print(f"\n===== SUMMARY ({N_SEEDS} seeds, {BUDGET} steps each, random agent {rand_avg:.1f}) =====")
    print(f"{'method':8s} {'train time (s)':>16s} {'final reward':>16s} {'steps to reward>=%d' % THRESH:>22s}")
    for k, v in R.items():
        print(f"{k:8s} {np.mean(v['times']):>9.0f} ± {np.std(v['times']):<4.0f} {np.mean(v['final']):>9.1f} ± {np.std(v['final']):<4.1f} "
              f"{np.nanmean(v['solve']) if not np.all(np.isnan(v['solve'])) else float('nan'):>14.0f}")
    print("(ES->PPO training time excludes the ES stage; add the ES time for the total.)")
    print("Bonus final training reward at %d steps: PPO %.1f | ES->PPO %.1f" % (BONUS_BUDGET,
          np.mean([c[-1, 1] for c in bonus["PPO"]]), np.mean([c[-1, 1] for c in bonus["ES->PPO"]])))