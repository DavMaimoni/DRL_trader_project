"""Plot of an agent's trades against the real price, on any period."""
import matplotlib.pyplot as plt
import numpy as np

from .envs import POSITIONS, make_env
from .evaluation import run_greedy_episode

POS_COLORS = {-1.0: "red", 0.0: None, 0.5: "palegreen", 1.0: "limegreen", 2.0: "darkgreen"}


def agent_vs_reality(agent, frame, title, show=True, initial_position=0):
    """Replays `frame` greedily (starting in cash) and shows, on aligned panels: the real BTC price with
    the background coloured by the agent's position (white = cash), the portfolio value against
    buy & hold, and the position over time. Returns a dict of summary metrics."""
    env = make_env(frame, initial_position=initial_position, verbose=0)
    res = run_greedy_episode(agent, env)
    n = len(res["positions"])
    dates, close = frame.index[:n], frame["close"].to_numpy()[:n]
    pos = res["positions"]
    hour_ret = np.r_[0.0, close[1:] / close[:-1] - 1]          # move earned during hour k, with position pos[k]
    invested = pos[1:] != 0
    hit = (np.sign(pos[1:]) == np.sign(hour_ret[1:]))[invested].mean() if invested.any() else np.nan
    summary = {"return": res["portfolio_return"], "buy & hold": res["market_return"],
               "excess": res["excess_return"], "changes": res["n_position_changes"],
               "direction right": hit, "cash": (pos == 0).mean(), "short": (pos == -1).mean(),
               "2x": (pos == 2).mean()}
    if show:
        fig, axes = plt.subplots(3, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1]})
        axes[0].plot(dates, close, color="k", lw=0.9)
        lo, hi = close.min() * 0.98, close.max() * 1.02
        for p, color in POS_COLORS.items():
            if color:
                axes[0].fill_between(dates, lo, hi, where=pos == p, step="post", color=color, alpha=0.3,
                                     label=f"position {p:g}")
        axes[0].set_ylim(lo, hi)
        axes[0].set_title(f"{title}: real BTC price (black), background = agent position (white = cash)")
        axes[0].legend(loc="upper left", fontsize=8, ncol=4)
        axes[1].plot(dates, res["valuations"] / res["valuations"][0], label="agent", color="tab:blue")
        axes[1].plot(dates, close / close[0], label="buy & hold (real price)", color="k", ls="--")
        axes[1].axhline(1, color="gray", lw=0.5)
        axes[1].set_ylabel("value (start = 1)")
        axes[1].legend(loc="upper left")
        axes[2].step(dates, pos, where="post", lw=0.8)
        axes[2].set_yticks(POSITIONS)
        axes[2].set_ylabel("position")
        for ax in axes:
            ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        print(f"{title} | agent {summary['return']:+.2%} | buy & hold {summary['buy & hold']:+.2%} | "
              f"excess {summary['excess']:+.2%} | position changes {summary['changes']} | "
              f"direction right {hit:.1%} of invested hours | time in cash {summary['cash']:.0%}")
    return summary
