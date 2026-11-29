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
              eval_every=EVAL_EVERY, print_every=50, label="", trade_penalty=0.0, exposure_penalty=0.0):
    """Train with epsilon-greedy; every `eval_every` episodes, evaluate greedily on the validation
    month and save the checkpoint if it is the best so far. Returns (train_history, val_history).

    Optional reward shaping, used for learning only (the environment's metrics are unchanged):
        learning reward = (log return - trade_penalty * |position change| - exposure_penalty * |position|) * reward_scale
    With both penalties at 0 (default), this is exactly the training of notebooks 01 and 02."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history = {"episode": [], "portfolio_return": [], "market_return": [], "loss": [], "q_mean": [],
               "epsilon": [], "bankrupt": []}
    val_history = []
    best_val = -np.inf
    start = time.time()

    for episode in range(1, n_episodes + 1):
        state, info = env.reset()
        prev_position = info["position"]
        done = truncated = False
        losses, q_means = [], []

        while not (done or truncated):
            action = agent.choose_action(state)
            next_state, reward, done, truncated, info = env.step(action)
            position = info["position"]
            shaped = (reward - trade_penalty * abs(position - prev_position)
                      - exposure_penalty * abs(position))
            prev_position = position
            agent.store_experience(state, action, shaped * reward_scale, next_state, done)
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


def train_ppo(agent, env, val_env, model_path, n_episodes=N_EPISODES, reward_scale=REWARD_SCALE,
              eval_every=EVAL_EVERY, print_every=50, label=""):
    """PPO training with the same budget and checkpoint selection as train_dqn: n_episodes random
    30-day windows; the policy is updated every `agent.rollout_length` environment steps (rollouts may
    span several episodes, as in TD6); every `eval_every` episodes, the greedy policy is evaluated on
    the validation month and the best checkpoint is saved. Returns (train_history, val_history)."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history = {"episode": [], "portfolio_return": [], "market_return": [], "actor_loss": [],
               "critic_loss": [], "entropy": [], "approx_kl": [], "clip_frac": [], "bankrupt": []}
    val_history = []
    best_val = -np.inf
    stats = {}
    steps_since_update = 0
    start = time.time()

    for episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        done = truncated = False

        while not (done or truncated):
            action, value, log_prob = agent.act(state)
            next_state, reward, done, truncated, _ = env.step(action)
            stored_reward = reward * reward_scale
            if truncated and not done:
                # Time limit: bootstrap from the final observation, then cut GAE at the boundary (TD6)
                stored_reward += agent.gamma * agent.value(next_state)
            agent.store(state, action, stored_reward, value, done or truncated, log_prob)
            state = next_state
            steps_since_update += 1

            if steps_since_update >= agent.rollout_length:
                next_value = 0.0 if (done or truncated) else agent.value(next_state)
                stats = agent.update(next_value)
                steps_since_update = 0

        port_ret, mkt_ret = episode_returns(env)
        history["episode"].append(episode)
        history["portfolio_return"].append(port_ret)
        history["market_return"].append(mkt_ret)
        for k in ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_frac"):
            history[k].append(stats.get(k, np.nan))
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
                print(f"{label} ep {episode:>4}/{n_episodes} | "
                      f"train ret {np.mean(history['portfolio_return'][recent]):+.2%} | "
                      f"entropy {np.nanmean(history['entropy'][recent]):.3f} | "
                      f"critic {np.nanmean(history['critic_loss'][recent]):.4f} | "
                      f"VAL {val['portfolio_return']:+.2%} (best {best_val:+.2%}) | "
                      f"{time.time() - start:.0f}s")

    return pd.DataFrame(history), pd.DataFrame(val_history)
