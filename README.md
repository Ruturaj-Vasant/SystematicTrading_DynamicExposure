# SPY Dynamic Exposure and Strategy Selection

Can short-term technical and volatility features (RSI, MACD, realized volatility, VIX, moving-average trend) be used to scale exposure to SPY and to predict which trend strategy will do best next? This was my final project for the Robo-Advisors and Systematic Trading course at NYU Stern; the write-up is in `Robo_Advisors_Systematic_Trading_Report.docx`.

## What I did

**Data.** Daily SPY (High, Low, Close) and VIX closes downloaded from Yahoo Finance with `yfinance` (`src/2_DataPrep_FeatureEngineering/Data_preparation_In_sample.py`). The exploration notebook works on 1,585 trading days from 2018-01-02 to 2024-04-19. A later window (2024 to 2025) was held out as an out-of-sample test.

**Step 1: pick a base strategy structure** (`src/1_Basic_MA_Crossover/`). Tested long-flat, long-short and short-only moving-average crossover systems over all 21 pairs drawn from windows 5, 10, 20, 30, 50, 100 and 200 days, and compared annual return, Sharpe ratio, maximum drawdown and time in market. The long-flat MA(5/20) crossover was carried forward.

**Step 2: features** (`src/2_DataPrep_FeatureEngineering/feature_engineering.py`, using the `ta` library):
- 5- and 20-day moving averages and a 5/20 trend flag
- 14-day RSI and the MACD histogram
- 10-day realized volatility, annualized
- VIX close, and a high-volatility flag (VIX above its 70th percentile)
- 1-, 5- and 10-day returns, and a trend x high-volatility interaction term

**Step 3: next-day direction model** (`src/3_Model_Training/3_Model_Training.py`). A random forest (`max_depth=5`) predicts whether SPY closes up the next day. Train/test is a chronological 80/20 split. I swept the probability threshold from 0.1 to 0.9 and used 0.3, trading precision for recall.

**Step 4: six strategies** (`src/4_Backtest/backtest_combined6.py`), each starting at $100:

| Strategy | Position rule |
|---|---|
| Buy & Hold | Always 100% long |
| MA Crossover | Long when MA5 > MA20, else flat |
| ML-Based | Long when model probability > 0.3, else flat |
| Vol-Scaled ML | ML signal, cut to 0.4x exposure in high-volatility regimes |
| Dynamic TCVS (trend-conditioned volatility scaling) | ML signal scaled by probability; up to 1.5x in uptrend + high volatility, 0.5x x probability in downtrend + high volatility |
| Mean-Reversion | ML signal at 1.5x in downtrend + high volatility, 0.5x in uptrend + high volatility, 1x otherwise |

Metrics for each: final value, annualized return, annualized volatility, Sharpe ratio (annual return / annual volatility, no risk-free rate), maximum drawdown, time in market, and number and share of leveraged days.

**Step 5: robustness by sub-period** (`src/4_Backtest/Final_test.py`). Re-ran all six strategies over five windows (2018-2019, Jan-May 2020, Jun 2020-2021, 2022, 2023 to Mar 2024). Output is `results/strategy_summary.csv`, per-period equity charts in `plots/test_periods/`, and return, Sharpe and drawdown heatmaps in `plots/summary/`.

**Step 6: which strategy dominates, and switching between them.**
- Labeled each day with the strategy that had the highest return (`src/prepare_strategy_labels.py`).
- Trained random forest classifiers to predict the dominant strategy from the same features (`src/3_Model_Training/train_best_strategy_classifier.py`, `train_strategy_selector.py`, `src/predict_next_month_strategy.py`).
- Backtested a monthly switching rule that only changes strategy when the classifier's confidence clears a threshold, in-sample and out-of-sample (`src/backtest_monthly_switching.py`, `src/backtest_monthly_switching_out_of_sample.py`).
- Profiled feature values (RSI, trend, VIX) around the dates where one strategy overtakes another (`src/detect_crossover_zones.py`, `src/profile_crossover_conditions.py`).

## Results

The two notebooks in `notebooks/` are exploratory only: price, VIX, return and indicator plots plus a feature correlation heatmap. They print no performance metrics.

Backtest numbers come from the scripts in `src/` and are saved in:
- `results/strategy_summary.csv`: all six strategies across the five sub-periods
- `reports/*.csv`: the MA crossover grid searches (long-flat, long-short, short-only, EMA variants)
- `results/monthly_strategy_switch_*.csv`: monthly switching returns and equity curves, in-sample and out-of-sample
- `Robo_Advisors_Systematic_Trading_Report.docx`: the full write-up with tables and charts (charts are also in `Images/`)

## How to run

Requirements: Python 3.12 and the pinned packages in `requirements.txt`. The code imports `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, `ta` and `yfinance`.

```
pip install -r requirements.txt
```

Run scripts from the repository root, since they read and write relative paths such as `data/`, `models/` and `results/`. The notebooks in `notebooks/` read `../data/`, so start Jupyter from inside `notebooks/`.

`data/` is listed in `.gitignore` and is not committed, so you have to download it first:

1. `python src/1_Basic_MA_Crossover/test_simple_ma_long_crossovers.py` downloads SPY (2018-2024) to `data/spy_vix_data.csv` if the file does not exist. `src/2_DataPrep_FeatureEngineering/Data_preparation_In_sample.py` downloads SPY and VIX together, but writes to `data/spy_vix_data_Long.csv`.
2. Feature and backtest scripts read `data/spy_vix_features.csv`. `feature_engineering.py` defines `add_features` and `add_regimes`, but its `__main__` block is currently pointed at the out-of-sample files. Change the input and output names to build the in-sample feature file.
3. `src/3_Model_Training/3_Model_Training.py` retrains `models/classifier.joblib`. Trained models are already committed in `models/`.
4. `src/4_Backtest/backtest_combined6.py` runs the six-strategy comparison, and `src/4_Backtest/Final_test.py` runs the sub-period test. `Final_test.py` expects `data/spy_vix_test_period_{1..5}.csv`, which no script in the repo creates.

## Files

| Path | Contents |
|---|---|
| `notebooks/01_explore_data.ipynb` | SPY and VIX price history, return distribution, SPY returns vs VIX |
| `notebooks/02_explore_feature.ipynb` | Moving averages, RSI, MACD, realized volatility, regime flags, feature correlations |
| `src/1_Basic_MA_Crossover/` | MA and EMA crossover grid searches (long-flat, long-short, short-only) |
| `src/2_DataPrep_FeatureEngineering/` | Data download and feature construction |
| `src/3_Model_Training/` | Random forest training for direction and strategy-dominance models |
| `src/4_Backtest/` | Strategy backtests, including the six-strategy comparison and sub-period test |
| `src/5_TestOutOfSample/` | Out-of-sample evaluation |
| `src/*.py` | Strategy labeling, dominance prediction, monthly switching, crossover profiling |
| `src/Test/` | Scratch experiments |
| `models/` | Trained classifiers (`joblib`) |
| `results/`, `reports/` | Backtest output CSVs |
| `plots/`, `Images/` | Charts used in the report |
| `Robo_Advisors_Systematic_Trading_Report.docx` | Final project report |
| `reports/Thresholdcalculation.docx` | Saved console output of the direction model's classification reports and threshold sweep |
| `requirements.txt` | Pinned Python dependencies |
