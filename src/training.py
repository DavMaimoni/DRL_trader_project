"""Training loop for DQN-family agents, with validation-based checkpoint selection."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import episode_returns, run_greedy_episode

N_EPISODES = 300           # 300 x 720 = 216k environment steps
REWARD_SCALE = 100.0       # hourly log returns ~1e-3 -> ~0.1 for learning (metrics unchanged)
EVAL_EVERY = 10


def train_dqn(agent, env, val_env, model_path, n_episodes=N_EPISODES, reward_scale=REWARD_SCALE,
              eval_every=EVAL_EVERY, print_every=50, label=""):
    """Train with epsilon-greedy; every `eval_every` episodes, evaluate greedily on the validation
    month and save the checkpoint if it is the best so far. Returns (train_history, val_history)."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history = {"episode": [], "portfolio_return": [], "market_return": [], "loss": [], "q_mean": [],
               "epsilon": [], "bankrupt": []}
    val_history = []
    best_val = -np.inf
    start = time.time()

    for episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        done = truncated = False
        losses, q_means = [], []

        while not (done or truncated):
            action = agent.choose_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.store_experience(state, action, reward * reward_scale, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
                q_means.append(agent.last_q_mean)
            state = next_state

        port_ret, mkt_ret = episode_returns(env)
        history["episode"].append(episode)
        history["portfolio_return"].append(port_ret)
        history["market_return"].append(mkt_ret)
        history["loss"].append(np.mean(losses) if losses else np.nan)
        history["q_mean"].append(np.mean(q_means) if q_means else np.nan)
        history["epsilon"].append(agent.epsilon)
        history["bankrupt"].append(bool(done))

        if episode % eval_every == 0:
            val = run_greedy_episode(agent, val_env)
            val_history.append({"episode": episode, "portfolio_return": val["portfolio_return"],
                                "market_return": val["market_return"],
                                "excess_return": val["excess_return"],
                                "n_position_changes": val["n_position_changes"]})
            is_best = val["portfolio_return"] > best_val
            if is_best:
                best_val = val["portfolio_return"]
                agent.save_model(model_path, extra={"episode": episode, "val_return": best_val})
            if print_every and episode % print_every == 0:
                recent = slice(-print_every, None)
                print(f"{label} ep {episode:>4}/{n_episodes} | eps {agent.epsilon:.3f} | "
                      f"train ret {np.mean(history['portfolio_return'][recent]):+.2%} | "
                      f"loss {np.nanmean(history['loss'][recent]):.4f} | "
                      f"Q {np.nanmean(history['q_mean'][recent]):+.3f} | "
                      f"VAL {val['portfolio_return']:+.2%} (best {best_val:+.2%}) | "
                      f"{time.time() - start:.0f}s")

    return pd.DataFrame(history), pd.DataFrame(val_history)
