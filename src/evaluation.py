"""Episode helpers and the course's evaluate_agent function (unchanged)."""
import time

import numpy as np
import pandas as pd


def parse_pct(value):
    return float(str(value).strip().strip("%")) / 100.0


def episode_returns(env):
    metrics = env.unwrapped.get_metrics()
    return parse_pct(metrics["Portfolio Return"]), parse_pct(metrics["Market Return"])


def run_greedy_episode(agent, env):
    """Plays one full episode with choose_action_eval and records the trajectory."""
    state, info = env.reset()
    states, valuations, positions = [state], [info["portfolio_valuation"]], [info["position"]]
    done = truncated = False
    while not (done or truncated):
        action = agent.choose_action_eval(state)
        state, reward, done, truncated, info = env.step(action)
        states.append(state)
        valuations.append(info["portfolio_valuation"])
        positions.append(info["position"])
    port_ret, mkt_ret = episode_returns(env)
    positions = np.asarray(positions, dtype=float)
    return {
        "portfolio_return": port_ret,
        "market_return": mkt_ret,
        "excess_return": port_ret - mkt_ret,
        "n_position_changes": int((np.diff(positions) != 0).sum()),
        "valuations": np.asarray(valuations),
        "positions": positions,
        "states": np.asarray(states, dtype=np.float32),
        "bankrupt": bool(done),
    }


def position_shares(positions, all_positions):
    s = pd.Series(positions).value_counts(normalize=True)
    return s.reindex([float(p) for p in all_positions], fill_value=0.0)


def evaluate_agent(agent, env, num_episodes=10, max_steps=None, render=False, csv_path="evaluation_results.csv", renderer_logs_dir="render_logs"):
    """
    Evaluate the agent on the environment for a number of episodes.
    """

    results = []
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        reward_total = 0.0
        while not done and not truncated:
            action = agent.choose_action_eval(obs)
            obs, reward, done, truncated, info = env.step(action)
            reward_total += reward
            step += 1
            if (max_steps is not None) and (step >= max_steps):
                break

        # Get metrics from the environment
        metrics = env.get_metrics()
        # Transform metrics
        # Assume metrics contain keys "Portfolio Return" and "Market Return" as strings like "45.24%"
        port_ret = float(metrics["Portfolio Return"].strip('%')) / 100.0
        market_ret = float(metrics["Market Return"].strip('%')) / 100.0

        results.append({
            "episode": ep+1,
            "portfolio_return": port_ret,
            "market_return": market_ret,
            "excess_return": port_ret - market_ret,
            "steps": step,
            "total_reward": reward_total,
        })
        if render:
            print(f"Eval Episode {ep+1}: Total Reward: {reward_total:.2f}, Portfolio Return: {port_ret:.2%}, Market Return: {market_ret:.2%}, Excess Return: {(port_ret - market_ret):.2%}, Steps: {step}")
            time.sleep(1)  # Pause between episodes in case the execution is too fast and files are not saved properly
            env.save_for_render(dir = renderer_logs_dir)

    df_results = pd.DataFrame(results)

    df_results.to_csv(csv_path, index=False)
    print(f"Saved submission to {csv_path}")

    return df_results
