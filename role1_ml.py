"""Role 1: PyTorch policy, hand-written Evolution Strategy, PPO (SB3), comparison + bonus."""
import time, sys, numpy as np, torch, torch.nn as nn, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from car_env import CarTrackEnv

torch.set_num_threads(1)
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 150_000   # env steps per method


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


def sb3_from_policy(env, pol):
    """PPO model whose actor mean is initialised from the ES policy (bonus)."""
    model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=[16, 16], vf=[64, 64]), activation_fn=nn.Tanh),
                n_steps=1024, batch_size=128, seed=0, verbose=0)
    lin = [m for m in pol.net if isinstance(m, nn.Linear)]
    tgt = [model.policy.mlp_extractor.policy_net[0], model.policy.mlp_extractor.policy_net[2], model.policy.action_net]
    for s, d in zip(lin, tgt): d.weight.data.copy_(s.weight.data); d.bias.data.copy_(s.bias.data)
    model.policy.log_std.data.fill_(-1.0)     # moderate exploration around ES mean
    return model


def train_ppo(env, budget, model=None):
    model = model or PPO("MlpPolicy", env, n_steps=1024, batch_size=128, seed=0, verbose=0)
    cb = CurveCB(); t0 = time.time(); model.learn(budget, callback=cb)
    return model, np.array(cb.curve), time.time() - t0


def evaluate_sb3(model, env, seeds=range(200, 210)):
    return np.mean([rollout(env, type("P", (), {"act": lambda s, o: model.predict(o, deterministic=True)[0]})(), s)[0] for s in seeds])


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); env = CarTrackEnv()
    print("== ES"); es_pol, es_curve, es_t = evolution_strategy(env, BUDGET)
    torch.save(es_pol.state_dict(), "es_policy.pt")
    print("== PPO scratch"); ppo, ppo_curve, ppo_t = train_ppo(env, BUDGET)
    print("== PPO initialised from ES (bonus)"); pre = sb3_from_policy(env, es_pol)
    pre_model, pre_curve, pre_t = train_ppo(env, BUDGET, pre)

    plt.figure(figsize=(8, 5))
    for c, lbl in [(es_curve, f"ES ({es_t:.0f}s)"), (ppo_curve, f"PPO scratch ({ppo_t:.0f}s)"),
                   (pre_curve, f"ES→PPO ({pre_t:.0f}s)")]:
        plt.plot(c[:, 0], c[:, 1], label=lbl)
    plt.xlabel("environment steps"); plt.ylabel("reward"); plt.legend(); plt.title("ES vs PPO")
    plt.savefig("es_vs_ppo.png", dpi=120)
    print(f"\nTraining time: ES {es_t:.0f}s | PPO {ppo_t:.0f}s | ES→PPO {pre_t:.0f}s (+ES {es_t:.0f}s)")
    print(f"Final eval reward: ES {np.mean([rollout(env, es_pol, s)[0] for s in range(200,210)]):.1f} | "
          f"PPO {evaluate_sb3(ppo, env):.1f} | ES→PPO {evaluate_sb3(pre_model, env):.1f}")