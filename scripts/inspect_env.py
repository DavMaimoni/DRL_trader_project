"""Inspect the instructor's trading environment before writing the baseline.

Runs the data-preparation and environment cells of 00_Project_Instruction.ipynb
verbatim (no copy of the logic), then prints observation / action / feature /
reward information.

Usage (from anywhere):  uv run python scripts/inspect_env.py
"""

import inspect
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "00_Project_Instruction.ipynb"
# The instructor code creates data/ and eval/ relative to the working directory.
os.chdir(ROOT)


def load_instructor_cells():
    """Return the source of the imports, data-preparation and env-setup cells."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    markers = ["import gym_trading_env", "def validate_hourly", 'gym.make("TradingEnv"']
    selected = []
    for marker in markers:
        matches = [src for src in code if marker in src]
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one cell containing {marker!r}, found {len(matches)}")
        selected.append(matches[0])
    return selected


ns = {}
for src in load_instructor_cells():
    exec(compile(src, str(NOTEBOOK), "exec"), ns)

np, pd = ns["np"], ns["pd"]
df_train, df_eval = ns["df_train"], ns["df_eval"]
env_train, POSITIONS = ns["env_train"], ns["POSITIONS"]
base_env = env_train.unwrapped

np.set_printoptions(precision=6, suppress=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", lambda v: f"{v:.6f}")


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


section("1. Observation")
np.random.seed(0)  # TradingEnv draws the initial position with the global np.random
obs, info = env_train.reset(seed=0)
print("observation_space :", env_train.observation_space)
print("obs.shape         :", obs.shape, "| dtype:", obs.dtype)
print("obs columns       :", base_env._features_columns)
print("obs after reset   :", obs)
print("initial position  :", info["position"], "(initial_position =", repr(base_env.initial_position) + ")")
print("obs is a view on env internal array:", np.shares_memory(obs, base_env._obs_array))

section("2. Actions")
print("action_space :", env_train.action_space)
print("POSITIONS    :", POSITIONS)

section("3. Feature scales (df_train)")
print(df_train.filter(like="feature").describe().T)

section("4. Reward on one random episode (env_train)")
np.random.seed(0)
env_train.reset(seed=0)
env_train.action_space.seed(0)
rewards, done, truncated = [], False, False
while not (done or truncated):
    _, r, done, truncated, info = env_train.step(env_train.action_space.sample())
    rewards.append(r)
rewards = np.asarray(rewards)
print(f"steps={len(rewards)}  done={done}  truncated={truncated}")
print(f"mean={rewards.mean():.3e}  std={rewards.std():.3e}  min={rewards.min():.3e}  max={rewards.max():.3e}")
print(f"sum={rewards.sum():.4f}  -> exp(sum)-1 = {np.expm1(rewards.sum()):.2%}")
print("env metrics:", env_train.unwrapped.get_metrics())

section("5. Market returns (close_last / close_first - 1)")
for name, frame in [("train", df_train), ("eval", df_eval)]:
    c = frame["close"]
    print(f"{name:5s}: {c.index[0]} close={c.iloc[0]:.2f} -> {c.index[-1]} close={c.iloc[-1]:.2f} : {c.iloc[-1] / c.iloc[0] - 1:+.2%}")

section("6. reset() behaviour")
sig = inspect.signature(type(base_env).__init__)
for p in ["windows", "max_episode_duration", "initial_position", "portfolio_initial_value", "verbose"]:
    print(f"{p:24s} default={sig.parameters[p].default!r:8s} used={getattr(base_env, p)!r}")
starts = []
for s in range(5):
    env_train.reset(seed=s)
    starts.append((base_env._idx, str(base_env.historical_info["date", 0]), base_env._position))
print("5 resets -> (idx, date, initial position):")
for row in starts:
    print("  ", row)
print("gym.make wrappers:", env_train)
print("max_episode_steps (TimeLimit):", env_train.spec.max_episode_steps)
