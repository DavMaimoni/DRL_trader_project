"""Generate eval/evaluation_results.csv for the final agent with the course's evaluate_agent.

Final agent: majority-vote ensemble of the 3 Double DQN models of experiment 02 (seeds 0, 1, 2, hard
target update), selected on the validation month (notebook 05). Each model votes for its greedy action;
the most frequent action wins, and ties are broken by the model with the best validation return.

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


class VoteEnsembleAgent:
    """Majority vote on the members' greedy actions; members[0] (best on validation) breaks ties."""

    def __init__(self, members):
        self.members = members

    def choose_action_eval(self, state):
        votes = [m.choose_action_eval(state) for m in self.members]
        counts = np.bincount(votes, minlength=len(POSITIONS))
        winners = np.flatnonzero(counts == counts.max())
        for v in votes:
            if v in winners:
                return int(v)


def main():
    splits = split_periods(load_data("data", verbose=False), verbose=False)
    obs_mean, obs_std = observation_stats(splits["fit"])
    env_fit, env_val, env_eval = make_envs(splits)

    ranked = []
    for seed in SEEDS:
        agent = DoubleDQNAgent(env_fit.observation_space.shape[0], len(POSITIONS), obs_mean, obs_std)
        agent.load_model(f"models/exp02/double_dqn_seed{seed}.pt")
        ranked.append((run_greedy_episode(agent, env_val)["portfolio_return"], seed, agent))
    ranked.sort(key=lambda r: -r[0])
    for val, seed, _ in ranked:
        print(f"Double DQN seed {seed}: validation return {val:+.2%}")
    print(f"Tie-breaker: seed {ranked[0][1]}")

    ensemble = VoteEnsembleAgent([agent for _, _, agent in ranked])
    print(f"Vote ensemble: validation return {run_greedy_episode(ensemble, env_val)['portfolio_return']:+.2%} "
          f"(buy & hold {market_return(splits['val']):+.2%})")

    set_seed(0)
    results = evaluate_agent(ensemble, env_eval, num_episodes=10, render=True, csv_path=CSV_PATH,
                             renderer_logs_dir=Path("eval") / "render_logs")
    print(results)
    print(f"Mean portfolio return {results['portfolio_return'].mean():+.2%} | "
          f"market {results['market_return'].mean():+.2%} | excess {results['excess_return'].mean():+.2%}")


if __name__ == "__main__":
    main()
