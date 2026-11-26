# drl-btc-trading

Deep Reinforcement Learning agents (DQN, Double DQN, PER, PPO) trained to trade BTC/USDT hourly data with Gym Trading Env. Baseline, evidence-driven optimisation and evaluation on Aug–Sep 2026.

## Installation

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically if missing).

```bash
uv sync
```

Then, in VS Code, open a notebook and select the `.venv` kernel (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on macOS/Linux).
Scripts run with `uv run python <script>.py`.

## Repository structure

```
.
├── 00_Project_Instruction.ipynb   # Instructor notebook (data download, env setup, evaluate_agent)
├── scripts/
│   └── inspect_env.py             # Inspects observations, actions, features and rewards
├── models/                        # Saved model weights
├── eval/
│   └── evaluation_results.csv     # Submission file (deliverable)
├── data/                          # Binance cache, created by the notebook (not versioned)
├── pyproject.toml / uv.lock       # Locked environment
└── README.md
```

Notebooks stay at the repository root: the instructor code creates `data/` and `eval/` relative to the working directory.
