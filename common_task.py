"""Common task: random agent (10 eps) + hill-climbing agent with reward-vs-iteration plot."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from car_env import CarTrackEnv


def run_episode(env, act_fn, seed):
    obs, _ = env.reset(seed=seed); total, n, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, _ = env.step(act_fn(obs)); total += r; n += 1; done = term or trunc
    return total, n


if __name__ == "__main__":
    env = CarTrackEnv()
    # determinism check
    a, _ = env.reset(seed=7); b, _ = env.reset(seed=7); assert np.allclose(a, b); print("reset(seed) deterministic: OK")

    rng = np.random.default_rng(0)
    res = [run_episode(env, lambda o: rng.uniform(-1, 1, 2), seed=s) for s in range(10)]
    print(f"Random agent, 10 episodes: avg reward = {np.mean([r for r,_ in res]):.2f}, "
          f"avg length = {np.mean([n for _,n in res]):.1f}")

    # Hill climbing on a linear policy: action = tanh(W @ obs + b)
    def policy(theta):
        W, b = theta[:14].reshape(2, 7), theta[14:]
        return lambda o: np.tanh(W @ o + b)
    def fitness(theta): return np.mean([run_episode(env, policy(theta), s)[0] for s in range(3)])

    theta = np.zeros(16); best = fitness(theta); curve = [best]
    for it in range(150):
        cand = theta + 0.3 * rng.standard_normal(16); f = fitness(cand)
        if f > best: theta, best = cand, f
        curve.append(best)
    print(f"Hill climbing: start {curve[0]:.1f} -> end {curve[-1]:.1f}")
    plt.plot(curve); plt.xlabel("iteration"); plt.ylabel("best reward"); plt.title("Hill climbing")
    plt.savefig("hill_climbing.png", dpi=120)