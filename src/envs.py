"""Environment construction (course settings) and observation statistics."""
import gymnasium as gym
import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import numpy as np
import pandas as pd

POSITIONS = [-1, 0, 0.5, 1, 2]        # -1 = short, 0 = out, 0.5 = half long, 1 = long, 2 = 2x leverage
TRADING_FEES = 0.01 / 100             # 0.01 % per trade
BORROW_INTEREST_RATE = 0.0003 / 100   # 0.0003 % per hour
EPISODE_LENGTH = 30 * 24              # training episodes = 30 days
N_DYNAMIC_FEATURES = 2                # last position taken, real position


def prepare_env_data(frame):
    # TradingEnv stores history dates without timezone information.
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def make_env(frame, positions=POSITIONS, **kwargs):
    return gym.make("TradingEnv", name="BTCUSD", df=prepare_env_data(frame), positions=positions,
                    trading_fees=TRADING_FEES, borrow_interest_rate=BORROW_INTEREST_RATE, **kwargs)


def make_envs(splits, positions=POSITIONS, episode_length=EPISODE_LENGTH):
    """env_fit: random 30-day windows; env_val: full validation month from cash; env_eval: course config."""
    env_fit = make_env(splits["fit"], positions, max_episode_duration=episode_length, verbose=0)
    env_val = make_env(splits["val"], positions, initial_position=0, verbose=0)
    env_eval = make_env(splits["eval"], positions)
    return env_fit, env_val, env_eval


def observation_stats(df_fit, n_dynamic=N_DYNAMIC_FEATURES):
    """Mean/std of the market features on the fit period; dynamic features are left unscaled."""
    cols = [c for c in df_fit.columns if "feature" in c]
    mean = np.concatenate([df_fit[cols].mean().to_numpy(), np.zeros(n_dynamic)]).astype(np.float32)
    std = np.concatenate([df_fit[cols].std().to_numpy(), np.ones(n_dynamic)]).astype(np.float32)
    std[std < 1e-8] = 1.0
    return mean, std


class MultiSegmentEnv:
    """Training environment over several separate segments of data (e.g. before and after a validation
    block). At each reset, one segment is drawn at random, with a probability proportional to its number
    of possible episode starts, so that no episode ever spans the gap between two segments."""

    def __init__(self, frames, positions=POSITIONS, episode_length=EPISODE_LENGTH):
        self.envs = [make_env(f, positions, max_episode_duration=episode_length, verbose=0) for f in frames]
        starts = np.array([max(len(f) - episode_length, 1) for f in frames], dtype=float)
        self.weights = starts / starts.sum()
        self.current = self.envs[0]
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

    def reset(self, **kwargs):
        self.current = self.envs[np.random.choice(len(self.envs), p=self.weights)]
        return self.current.reset(**kwargs)

    def step(self, action):
        return self.current.step(action)

    @property
    def unwrapped(self):
        return self.current.unwrapped
