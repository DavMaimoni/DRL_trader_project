"""Generate eval/evaluation_results.csv for the final agent with the course's evaluate_agent.

Final agent: normalised Q-mean ensemble of the 3 Double DQN models of experiment 02 (seeds 0, 1, 2)
(hard target update), as QEnsembleAgent(mode="mean") in notebook 05. For each state, each model's
Q-vector is standardised over the 5 actions ((q - mean) / (std + 1e-8)), the 3 vectors are averaged,
and the action with the highest mean is taken.

Usage (from the project root):  uv run python scripts/make_submission.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root, so that `src` is importable

from src.agents import DoubleDQNAgent, set_seed
from src.data import load_data, market_return, split_periods
from src.envs import POSITIONS, make_envs, observation_stats
from src.evaluation import evaluate_agent, run_greedy_episode

SEEDS = [0, 1, 2]
CSV_PATH = Path("eval") / "evaluation_results.csv"


class QMeanEnsembleAgent:
    """Argmax of the members' per-state standardised Q-vectors, averaged (notebook 05, mode="mean")."""

    def __init__(self, members):
        self.members = members

    def normalised_q(self, state):
        state = np.asarray(state, dtype=np.float32)[None, :]
        qs = np.stack([m.q_values(state)[0] for m in self.members])          # (n_models, n_actions)
        return (qs - qs.mean(axis=1, keepdims=True)) / (qs.std(axis=1, keepdims=True) + 1e-8)

    def choose_action_eval(self, state):
        return int(np.argmax(self.normalised_q(state).mean(axis=0)))


def main():
    splits = split_periods(load_data("data", verbose=False), verbose=False)
    obs_mean, obs_std = observation_stats(splits["fit"])
    env_fit, env_val, env_eval = make_envs(splits)

    members = []
    for seed in SEEDS:
        agent = DoubleDQNAgent(env_fit.observation_space.shape[0], len(POSITIONS), obs_mean, obs_std)
        agent.load_model(f"models/exp02/double_dqn_seed{seed}.pt")
        print(f"Double DQN seed {seed}: validation return "
              f"{run_greedy_episode(agent, env_val)['portfolio_return']:+.2%}")
        members.append(agent)

    ensemble = QMeanEnsembleAgent(members)
    print(f"Q-mean ensemble: validation return {run_greedy_episode(ensemble, env_val)['portfolio_return']:+.2%} "
          f"(buy & hold {market_return(splits['val']):+.2%})")

    set_seed(0)
    results = evaluate_agent(ensemble, env_eval, num_episodes=10, render=True, csv_path=CSV_PATH,
                             renderer_logs_dir=Path("eval") / "render_logs")
    print(results)
    print(f"Mean portfolio return {results['portfolio_return'].mean():+.2%} | "
          f"market {results['market_return'].mean():+.2%} | excess {results['excess_return'].mean():+.2%}")


if __name__ == "__main__":
    main()
