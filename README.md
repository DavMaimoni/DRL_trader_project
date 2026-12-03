# drl-btc-trading

Deep Reinforcement Learning agents trained to trade **BTC/USDT** on hourly Binance candles in [Gym Trading Env](https://gym-trading-env.readthedocs.io/). The project follows the course's three steps: a **baseline** (DQN), an **analysis** of its behaviour, and **evidence-driven optimisation** (Double DQN, cautious reward shaping, trend features, a new validation split, Polyak averaging, ensembles of seeds, and PPO as a second algorithm).

**Final agent:** a normalised Q-mean ensemble of 3 Double DQN models (seeds 0, 1, 2) from experiment 02: validation +23.4 %, evaluation +4.9 % (mean of the 10 submission episodes; buy & hold +21.1 %). Its submission file is [`eval/evaluation_results.csv`](eval/evaluation_results.csv).

---

## 1. Task

| Item | Setting |
|---|---|
| Market | BTC/USDT, 1-hour candles (Binance public API) |
| Training data | 17 Aug 2025 → 16 Aug 2026 (8,760 h) |
| Evaluation period (fixed by the course) | 17 Aug 2026 00:00 → 17 Sep 2026 00:00 UTC (744 h), never used for training or checkpoint selection |
| Validation | our own choice: the last 30 days of the training data (18 Jul → 16 Aug 2026); notebook 04 also tests a block inside the year (March 2026) |
| Observation | 5 course features (hourly return, open/high/low ratios to close, normalised volume) + last position + real position; optionally 5 trend features (1-, 3- and 7-day returns, 1-day volatility, distance to the 7-day average) |
| Actions | 5 positions `[-1, 0, 0.5, 1, 2]`: short, cash, half long, long, 2× leverage |
| Costs | 0.01 % trading fees, 0.0003 % borrow interest per hour (short and leverage) |
| Reward | hourly log return of the portfolio; summed over an episode, it equals log(final value / initial value) |
| Metrics | portfolio return, market return (buy & hold), excess return |

---

## 2. Results at a glance

**Validation month** (decision criterion; buy & hold −1.6 %) and **evaluation month** (reported only; buy & hold **+21.1 %**), mean over seeds 0, 1, 2 unless stated:

| Approach | Notebook | Validation (selected checkpoint) | Evaluation |
|---|---|---|---|
| DQN | 02 | +18.4 % | 0.0 % |
| **Double DQN** | 02 | **+22.4 %** | +8.3 % |
| Double DQN + Polyak averaging | 05 | +18.7 % | −7.0 % |
| **Normalised Q-mean ensemble of 3 Double DQN models, seeds 0, 1, 2 (final agent)** | 05 | **+23.4 %** | **+4.9 %** (submission CSV, mean of 10 episodes) |
| PPO v1 | 06 | +4.1 % | −13.1 % |
| PPO v2 | 07 | +14.0 % | +4.6 % |
| *Buy & hold* | – | *−1.6 %* | *+21.1 %* |
| *Always 2× leverage* | – | *−3.2 %* | *+42.2 %* |

**No agent beats buy & hold on average on the evaluation month.** The month rises strongly (+21.1 %), which favours staying invested, and at the hourly scale none of our agents guesses the direction of the next hour better than chance (≈ 51 %).

The final agent scores +4.9 % on evaluation: better than DQN over 3 seeds (0.0 %) and PPO v2 (+4.6 %), but below the mean of the 3 Double DQN models taken separately (+8.3 %, pulled up by one seed at +24.9 %).

The final agent averages the normalised Q-values of the 3 Double DQN models (seeds 0, 1, 2). Experiment 02 showed that the seed alone moves the evaluation result by about 40 points, so we combine the models instead of betting on one seed. Its validation return (+23.4 %) is above the mean of the single Double DQN models (+22.4 %).

### Baseline vs final agent

Same measures for every agent (`scripts/compare_baseline_final.py`, [`eval/comparison_baseline_final.csv`](eval/comparison_baseline_final.csv)): evaluation = mean of 10 episodes after `set_seed(0)`; position changes and direction right (share of invested hours where the position's sign matches the next hour's move) on the evaluation month; mean ± std over seeds 0, 1, 2 where stated.

| Agent | Validation | Evaluation | Position changes | Direction right |
|---|---|---|---|---|
| Baseline DQN (seed 42, notebook 01) | +23.1 % | +23.1 % | 308 | 51.1 % |
| DQN, 3 seeds | +18.4 % ± 1.1 % | 0.0 % ± 15.7 % | 406 | 49.5 % |
| Double DQN, 3 seeds | +22.4 % ± 6.1 % | +8.3 % ± 14.4 % | 384 | 50.3 % |
| **Final agent (Q-mean ensemble)** | **+23.4 %** | **+4.9 %** | 343 | 50.7 % |
| *Buy & hold* | *−1.6 %* | *+21.1 %* | *1* | *50.7 %* |

The baseline and the final agent have almost the same validation return (+23.1 % vs +23.4 %), but the baseline's evaluation return is not reproduced by the same DQN over 3 other seeds (0.0 % ± 15.7 %); neither agent trades less (308 vs 343 changes) and both guess the hourly direction right about 51 % of the time.

![Baseline (seed 42) vs final agent](eval/comparison_baseline_final.png)

---

## 3. Experiments, step by step

Each notebook ends with an analysis of its results and the reason for the next step.

| # | Notebook | Question | What we did | Main result | Next step |
|---|---|---|---|---|---|
| 01 | `01_baseline_dqn.ipynb` | Does a course DQN learn anything? | DQN from TD3, adapted to trading: z-score observations, reward × 100, random 30-day training windows, per-step ε decay, checkpoint selected on validation | +23.1 % on evaluation (seed 42), but 308 position changes per month, the right direction in 51.1 % of invested hours, a return before fees reached by shuffling its positions at random in 15 % of trials, and memorisation (+105 % per training window) | is it luck? is Q overestimated? |
| 02 | `02_dqn_vs_double_dqn.ipynb` | Seed variance; does Double DQN fix overestimation? | DQN and Double DQN, seeds 0–2 | Double DQN reduces and stabilises overestimation (−0.6 ± 0.8 vs +0.9 ± 3.1) and is slightly better on validation; the seed alone moves the evaluation by ≈ 40 points (−18 % to +25 %) | the problem is behaviour (over-trading), not the TD target |
| 03 | `03_cautious_dqn_seed2.ipynb` | Can penalties, a confidence threshold or trend features make the agent cautious? | trading and exposure penalties, threshold δ on Q-gaps, trend features (seed 2) | 30 % fewer trades, but no cash by default; trend features increase memorisation; any δ > 0 lowers the return | root cause: memorisation of a single falling year; recent months unused |
| 04 | `04_recent_data_strong_penalty_seed2.ipynb` | Does training on the recent months help? How to get "cash by default"? | validation moved to March 2026 (7-day embargo); runs C0–C3 with trading penalty λ, exposure penalty μ calibrated on the training drift, trend features | strong penalty → frozen short (97 %); **C2: cash 42–45 %, 5× fewer trades**; **C3: follows multi-day trends** on both unseen months; single seed only | make the best algorithm less dependent on luck |
| 05 | `05_double_dqn_polyak_ensemble.ipynb` | Do Polyak averaging and ensembles of seeds stabilise Double DQN? | soft target update τ = 0.005; ensemble by normalised Q-averaging of the 3 seeds | Polyak brings overestimation back (target too close to the online network); **the Q-mean ensemble gives one result instead of a seed lottery**: hard update +23.4 % validation, +5.0 % evaluation (notebook run; initial positions drawn differently from the submission CSV) (single models −1 % to +25 %, mean +8.3 %); Polyak +6.2 % evaluation (single models −24 % to +17 %) | try the second algorithm |
| 06 | `06_ppo_3_seeds.ipynb` | Does PPO do better? | PPO from TD6, same protocol and budget | worse (+4.1 % validation, −13.1 % evaluation): underfitting, noisy advantages, hesitant policy, one seed collapsing to short; but no memorisation | fix the diagnosed issues |
| 07 | `07_ppo_v2_ensemble.ipynb` | Can PPO be fixed? | entropy β = 0.02 (constant), running reward normalisation, 15 epochs, 2× budget, ensemble of the 3 actors (mean of softmax, then argmax) | clear improvement (+14.0 % validation, +4.6 % evaluation, no collapse), still underfitting; the actor ensemble is less confident and weaker on validation | final choice and conclusion |

Final submission: `scripts/make_submission.py` (normalised Q-mean ensemble of the 3 Double DQN models of experiment 02, seeds 0, 1, 2, evaluated with the course's `evaluate_agent`).

---

## 4. Key findings

1. **The seed decides a lot.** With identical code, one Double DQN run scores −1 % and another +25 % on the evaluation month. Every configuration is therefore compared over 3 seeds, and the final agent is an ensemble of seeds.
2. **Double DQN works as the course predicts**: lower and more stable Q-value overestimation than DQN.
3. **The agents memorise the training year** (+80 % to +3,500 % on data already seen), while their hourly direction hit rate stays at ≈ 51 %. Penalties on trading and exposure reduce memorisation and over-trading; the only usable signal is the multi-day trend.
4. **Reward shaping must be calibrated.** A strong trading penalty freezes the agent on the training year's average drift (short); an exposure penalty slightly above that drift makes cash the default.
5. **Ensembles reduce variance**, in line with the FinRL Contest 2024 results on BTC, **but do not reliably raise the mean**: with hard target updates the Q-mean ensemble scores +4.9 % on evaluation against a +8.3 % mean for the single models.
6. **PPO underfits** this noisy, data-poor problem with the TD6 settings; a constant entropy bonus and reward normalisation help but do not close the gap with Double DQN.

---

## 5. Repository structure

```
.
├── 00_Project_Instruction.ipynb          # course notebook (data download, environment, evaluate_agent)
├── 01_baseline_dqn.ipynb                 # baseline DQN (seed 42) and its analysis
├── 02_dqn_vs_double_dqn.ipynb            # DQN vs Double DQN, 3 seeds
├── 03_cautious_dqn_seed2.ipynb           # penalties, confidence threshold, trend features
├── 04_recent_data_strong_penalty_seed2.ipynb  # validation inside the year, cautious agents C0–C3
├── 05_double_dqn_polyak_ensemble.ipynb   # Polyak averaging, ensembles of seeds (final agent)
├── 06_ppo_3_seeds.ipynb                  # PPO v1, 3 seeds
├── 07_ppo_v2_ensemble.ipynb              # PPO v2 and actor ensemble; overall conclusion
├── src/
│   ├── data.py         # download, validation, course features, trend features, data splits
│   ├── envs.py         # positions, fees, environments, normalisation, multi-segment training env
│   ├── agents.py       # DQN, Double DQN, PPO, reference agents, confidence threshold
│   ├── training.py     # training loops (DQN family, PPO) with validation-based checkpoint selection
│   ├── evaluation.py   # episode helpers and the course's evaluate_agent (unchanged)
│   └── plots.py        # agent vs reality plots (price, positions, portfolio vs buy & hold)
├── scripts/
│   ├── make_submission.py   # generates eval/evaluation_results.csv for the final agent
│   ├── inspect_env.py       # inspects observations, actions, features and rewards
│   └── push_when_done.py    # waits for experiment 02, verifies its outputs, commits and pushes
├── models/                  # trained weights, one folder per experiment
├── eval/
│   ├── evaluation_results.csv   # submission file (deliverable)
│   └── exp02/, exp03/, …        # training histories, result tables and figures per experiment
├── data/                    # Binance cache, created on first run (not versioned)
└── pyproject.toml / uv.lock # locked environment
```

Notebooks stay at the repository root: the data and evaluation folders are created relative to the working directory.

---

## 6. Reproducing the results

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically if missing).

```bash
uv sync                                       # creates .venv with the locked dependencies
```

1. Open a notebook in VS Code and select the `.venv` kernel (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on macOS/Linux).
2. Run the notebooks in order (01 → 07). Training loops are **resumable**: runs whose model and history files already exist are skipped (`RERUN = False`). A DQN-family run takes ≈ 9–14 minutes on a laptop CPU plugged in to mains power; a PPO run ≈ 5–12 minutes. No GPU is needed.
3. Generate the submission file:

```bash
uv run python scripts/make_submission.py
```

The evaluation episodes differ only by the environment's random initial position; each episode has 743 steps (744 hourly candles).

---

## 7. Methodological rules we followed

- Training uses only data before 17 Aug 2026, with no overlap with the evaluation period.
- Checkpoints, hyperparameters and the algorithm are chosen on the validation month; evaluation returns are reported as they are.
- The final agent averages the normalised Q-values of the 3 Double DQN models (seeds 0, 1, 2). Experiment 02 showed that the seed alone moves the evaluation result by about 40 points, so we combine the models instead of betting on one seed. Its validation return (+23.4 %) is above the mean of the single Double DQN models (+22.4 %). The 40-point seed effect behind this choice was measured on the evaluation month (experiment 02), so the choice of an ensemble is not fully blind to it.
- Features are causal (past candles only); a test checks that removing future data leaves them unchanged.
- Normalisation statistics and reward-shaping constants are computed on the training data only.

## 8. Limitations and possible improvements

- **Validation**: a single 30-day month is noisy (6–8 points between consecutive checkpoints) and rewards lucky checkpoints; several validation windows and selection on the mean would be more robust.
- **Data**: one year of a single asset is easy to memorise; a longer history (2–3 years, allowed by the course) would cover several market regimes.
- **Cautious agents**: C2 (cash by default) and C3 (trend following) were tested on a single seed; an ensemble of Double DQN trained with these settings is the most promising next step.
- **Other ideas**: a lower discount factor γ (actions do not move the price), Polyak averaging with a much smaller τ (0.001), Gaussian noise on the observations against memorisation, and more training steps for PPO.
