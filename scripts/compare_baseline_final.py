"""Compare the lucky baseline of notebook 01 (DQN, seed 42) with the final agent (normalised Q-mean ensemble
of the 3 Double DQN models of experiment 02, seeds 0, 1, 2), with the same measures on both periods.

Agents: baseline DQN seed 42; DQN over 3 seeds (exp. 02, mean +/- std); Double DQN over 3 seeds (exp. 02,
mean +/- std); final agent; buy & hold (reference).
Measures, on the validation month (one greedy episode from cash) and on the evaluation month (mean of 10
episodes after set_seed(0), course configuration): return, excess return vs buy & hold, position changes,
share of invested hours with the right direction, share of time in cash, and cost of the trading fees
(same positions replayed without fees). For the baseline and the final agent, a permutation test: the
agent's positions are shuffled at random (1000 draws, seed 0) and we report the share of draws whose
return before fees is at least the agent's.

Usage (from the project root):  uv run python scripts/compare_baseline_final.py
"""
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root, so that `src` is importable

from scripts.make_submission import QMeanEnsembleAgent
from src.agents import ConstantAgent, DoubleDQNAgent, DQNAgent, set_seed
from src.data import load_data, split_periods
from src.envs import BORROW_INTEREST_RATE, POSITIONS, make_envs, prepare_env_data
from src.evaluation import run_greedy_episode

SEEDS = [0, 1, 2]
N_EVAL_EPISODES = 10
N_PERMUTATIONS, PERMUTATION_SEED = 1000, 0
CSV_PATH = Path("eval") / "comparison_baseline_final.csv"
PNG_PATH = Path("eval") / "comparison_baseline_final.png"
VAL_COLOR, EVAL_COLOR = "#2F6F9F", "#D9692A"


class ReplayAgent:
    """Replays a recorded sequence of positions (used to price the same trades without fees)."""

    def __init__(self, positions):
        self.actions = iter([POSITIONS.index(p) for p in positions[1:]])

    def choose_action_eval(self, state):
        return next(self.actions)


def hourly_moves(frame, n):
    close = frame["close"].to_numpy()[:n]
    return np.r_[0.0, close[1:] / close[:-1] - 1]          # move earned during hour k, with position pos[k]


def gross_return(positions, moves):
    """Return before fees and borrow interest of holding positions[k] during hour k (k >= 1)."""
    return float(np.prod(1 + positions[1:] * moves[1:]) - 1)


def episode_measures(res, frame):
    """Same measures as src/plots.agent_vs_reality, plus the cost of the trading fees."""
    pos = res["positions"]
    moves = hourly_moves(frame, len(pos))
    invested = pos[1:] != 0
    hit = (np.sign(pos[1:]) == np.sign(moves[1:]))[invested].mean() if invested.any() else np.nan
    no_fee_env = gym.make("TradingEnv", name="BTCUSD", df=prepare_env_data(frame), positions=POSITIONS,
                          trading_fees=0.0, borrow_interest_rate=BORROW_INTEREST_RATE,
                          initial_position=float(pos[0]), verbose=0)
    no_fee = run_greedy_episode(ReplayAgent(pos), no_fee_env)
    return {"return": res["portfolio_return"], "excess": res["excess_return"],
            "position_changes": res["n_position_changes"], "direction_right": hit,
            "cash": float((pos == 0).mean()), "fees_cost": no_fee["portfolio_return"] - res["portfolio_return"]}


def permutation_share(results, frame, rng):
    """Share of random shuffles of the agent's positions whose return before fees is >= the agent's."""
    shares = []
    for res in results:
        pos = res["positions"]
        moves = hourly_moves(frame, len(pos))
        agent_gross = gross_return(pos, moves)
        draws = [gross_return(np.r_[pos[0], rng.permutation(pos[1:])], moves) for _ in range(N_PERMUTATIONS)]
        shares.append(np.mean(np.asarray(draws) >= agent_gross))
    return float(np.mean(shares))


def measure_agent(agent, envs, frames):
    """Validation: one greedy episode from cash. Evaluation: mean of 10 episodes after set_seed(0)."""
    val = [run_greedy_episode(agent, envs["val"])]
    set_seed(0)
    evals = [run_greedy_episode(agent, envs["eval"]) for _ in range(N_EVAL_EPISODES)]
    out = {}
    for period, results in [("validation", val), ("evaluation", evals)]:
        rows = pd.DataFrame([episode_measures(r, frames[period]) for r in results])
        out[period] = (rows.mean(), results)
    return out


def main():
    splits = split_periods(load_data("data", verbose=False), verbose=False)
    env_fit, env_val, env_eval = make_envs(splits)
    envs = {"val": env_val, "eval": env_eval}
    frames = {"validation": splits["val"], "evaluation": splits["eval"]}
    state_size, n_actions = env_fit.observation_space.shape[0], len(POSITIONS)

    def load(cls, path):
        agent = cls(state_size, n_actions, np.zeros(state_size), np.ones(state_size))   # stats come from the file
        agent.load_model(path)
        return agent

    baseline = load(DQNAgent, "models/baseline_dqn.pt")
    dqns = [load(DQNAgent, f"models/exp02/dqn_seed{s}.pt") for s in SEEDS]
    ddqns = [load(DoubleDQNAgent, f"models/exp02/double_dqn_seed{s}.pt") for s in SEEDS]
    final = QMeanEnsembleAgent(ddqns)

    groups = [("Baseline DQN (seed 42)", [baseline], True),
              ("DQN, 3 seeds", dqns, False),
              ("Double DQN, 3 seeds", ddqns, False),
              ("Final agent (Q-mean ensemble)", [final], True),
              ("Buy & hold", [ConstantAgent(POSITIONS.index(1), "buy & hold")], False)]

    rng = np.random.default_rng(PERMUTATION_SEED)
    rows = []
    for name, members, permutation in groups:
        measured = [measure_agent(m, envs, frames) for m in members]
        for period in ["validation", "evaluation"]:
            per_member = pd.DataFrame([m[period][0] for m in measured])
            row = {"agent": name, "period": period, "n_models": len(members)}
            for col in per_member.columns:
                row[col] = per_member[col].mean()
                row[f"{col}_std"] = per_member[col].std() if len(members) > 1 else np.nan
            row["permutation_share_at_least_as_good"] = (
                permutation_share(measured[0][period][1], frames[period], rng) if permutation else np.nan)
            rows.append(row)
    table = pd.DataFrame(rows)
    CSV_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(CSV_PATH, index=False)
    print(f"Saved {CSV_PATH}")

    show = table.set_index(["agent", "period"])
    fmt = pd.DataFrame({
        "return": [f"{r:+.1%}" + (f" ± {s:.1%}" if pd.notna(s) else "") for r, s in zip(show["return"], show["return_std"])],
        "excess": show["excess"].map("{:+.1%}".format),
        "changes": show["position_changes"].map("{:.0f}".format),
        "direction right": show["direction_right"].map("{:.1%}".format),
        "cash": show["cash"].map("{:.0%}".format),
        "fees cost": show["fees_cost"].map("{:.1%}".format),
        "permutation >=": show["permutation_share_at_least_as_good"].map(lambda v: "" if pd.isna(v) else f"{v:.1%}"),
    }, index=show.index)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(fmt)

    # ---------- figure: grouped bars, validation vs evaluation ----------
    names = [g[0] for g in groups]
    labels = ["Baseline DQN\n(seed 42)", "DQN\n(3 seeds)", "Double DQN\n(3 seeds)", "Final agent\n(Q-mean ensemble)",
              "Buy & hold"]
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100, facecolor="white")
    x, width = np.arange(len(names)), 0.38
    for offset, period, color, label in [(-width / 2, "validation", VAL_COLOR, "Validation (18 Jul – 16 Aug 2026)"),
                                         (width / 2, "evaluation", EVAL_COLOR, "Evaluation (17 Aug – 16 Sep 2026, mean of 10 episodes)")]:
        sub = show.xs(period, level="period").loc[names]
        err = sub["return_std"].fillna(0).to_numpy() * 100
        bars = ax.bar(x + offset, sub["return"] * 100, width, color=color, label=label,
                      yerr=np.where(err > 0, err, np.nan), capsize=8, error_kw={"elinewidth": 2, "ecolor": "#333333"})
        for b, v, e in zip(bars, sub["return"] * 100, err):
            y = v + (e if v >= 0 else -e)
            ax.annotate(f"{v:+.1f} %", (b.get_x() + b.get_width() / 2, y), xytext=(0, 6 if v >= 0 else -22),
                        textcoords="offset points", ha="center", fontsize=15, color="#222222")
    ax.axhline(0, color="#444444", lw=1)
    ax.set_xticks(x, labels, fontsize=16)
    ax.set_ylabel("Portfolio return (%)", fontsize=16)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_title("Baseline (seed 42) vs final agent", fontsize=24, pad=18)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.set_ylim(top=max(40.0, ax.get_ylim()[1]))
    ax.legend(fontsize=14, frameon=False, loc="upper center", ncol=2)
    fig.text(0.99, 0.01, "Error bars: standard deviation over seeds 0, 1, 2", ha="right", fontsize=12, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(PNG_PATH, facecolor="white")
    print(f"Saved {PNG_PATH}")


if __name__ == "__main__":
    main()
