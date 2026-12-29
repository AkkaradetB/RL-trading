# New RL trade algo

Trading models for the Nasdaq-100 (QQQ) and the S&P 500 (SPY), built around a small reinforcement-learning agent. Every model goes long, holds cash or goes short. They are tested on real market prices, with costs and dividends, and compared with simply buying and holding.

**This is research, not financial advice. All results are backtests.**

## Results

$10,000 at the start of 2018, trading QQQ until 22 December 2026:

| Model | Ends at | Worst drawdown |
|---|---|---|
| **Fast model** | **$59,503** | −20.5% |
| Original + price action + trend | $47,357 | −36.7% |
| *Buy and hold* | *$45,227* | *−34.8%* |
| Original + price action | $37,983 | −35.0% |
| Original agent | $34,780 | −39.6% |
| Flexible hold | $33,050 | −30.2% |
| More shorts | $31,738 | −30.2% |
| Multi-position | $26,498 | −19.2% |
| Algo signals + RL | $23,727 | −17.9% |
| **Full model** | $23,205 | **−16.6%** |

Read these numbers with care:

- **Only two models beat buy and hold on money, and the lead may be luck.** In a block bootstrap, a model without any skill shows a lead as big as the fast model's 31% of the time. For the best of nine models it is 75%.
- **The fast model lagged before 2018.** From February 2014 to 2026 it made $49,330 (−31.7%), against $85,168 (−35.0%) for buy and hold.
- **Its smaller drawdown is better supported.** It fell less than buy and hold in 99% of bootstrap runs since 2018, and in 92% since 2014.
- **It trades about 350 times a year.** With double costs it makes $31,512 since 2018, less than buy and hold. Tax is not counted.

On the S&P 500, where nothing was trained, the fast model made $15,691 (−14.4%) in 2022–2026, against $16,126 (−24.3%) for buy and hold.

## Quick start

Python 3.10 or newer. The data is included, so nothing has to be downloaded first.

```bash
pip install -r requirements.txt
python fast_model.py                # the fast model on QQQ, 2018-2026 (2 seconds)
python fast_model.py 2022 2024      # other years, from 2014
python fast_model_spx500.py         # the fast model on SPY, trained on the Nasdaq-100 only
```

Open the dashboards in a browser. They are single files and need no server:

| Page | Shows |
|---|---|
| `new_dashboard.html` | all ten Nasdaq-100 models: accounts, drawdowns, trades, latest signals, every year since 2003 |
| `spx500_dashboard.html` | the S&P 500 test, next to the same models on the Nasdaq-100 |
| `dashboard.html` | the older page, with more detail on each model |

On GitHub, download a page first: GitHub shows only its code.

### Update prices and results

```bash
python download_data.py                  # new Nasdaq-100 prices
python compare_rewards.py                # every model again, dashboard.html and new_dashboard.html (20 seconds)
python fast_model_spx500.py download     # new S&P 500 prices and spx500_dashboard.html
```

### Checks

```bash
python run.py --check        # the original agent never uses later prices
python check_leaks.py        # the same for every newer model: replaces the future with made-up prices (30 seconds)
```

## How the models work

| Model | Idea |
|---|---|
| Original agent | A contextual bandit. Its state is MACD, RSI, 20-day momentum and the signal of a memory model that looks for similar past days. A signal lasts 5 trading days. |
| + price action | The agent's learned values are adjusted for up trend, down trend or range. |
| + trend | Always long while the index is above its 200-day average. Below it, the agent decides. |
| **Fast model** | Holds the trend model's position overnight. By day it goes long or short by the hour when the price leaves its normal range for that time of day. The hourly part is a fixed rule, not RL. |
| Full model | Rewarded for profit and punished for drawdown. The position shrinks when the market is wild or the account falls. |
| Flexible hold, more shorts | Original + price action with one-day shorts, and longs of different length. |
| Multi-position | Several small positions at once, each with its own time window. |
| Algo signals + RL | Simple algorithms give the signals. The agent picks one and sets the size. |

The agent learns day by day and only from outcomes already known on that day. Rules were chosen on 2003–2017, and the fast model's settings on April to December 2024. Later years were only looked at, but many models were compared on them.

## Files

```
fast_model.py              the fast model on its own; change its settings under CFG
fast_model_spx500.py       the same on the S&P 500, without training there
compare_rewards.py         runs every model and builds two dashboards
check_leaks.py             data-leak tests
download_data.py           real prices from Yahoo Finance
run.py, sensitivity.py     the original project
src/                       the models, backtests and dashboard code; settings are in src/config.py
data/real/, data/spx500/   the prices the new models use
results/                   tables written by the scripts
docs/ORIGINAL_README.md    the original project's own description
extended_study/, slides/, report.html    more of the original project
```

## Data

| Files | Source |
|---|---|
| Daily prices in `data/real/` and `data/spx500/`, hourly prices since January 2024 | Yahoo Finance |
| `data/real/qqq_hourly_2014_2024.csv` | Public one-minute QQQ prices, [Maxim37/timeseries-1m-QQQ-10y](https://huggingface.co/datasets/Maxim37/timeseries-1m-QQQ-10y) (no licence stated), and Dukascopy for three days |
| `data/spx500/us500_hourly_2021_2024.csv` | US500 ticks from Dukascopy, [CarlosSilva1/us500-ticks](https://huggingface.co/datasets/CarlosSilva1/us500-ticks) (CC BY 4.0), turned into hourly prices and scaled to SPY |
| Other files in `data/` and `extended_study/` | From the original project; see its README |

The hourly files were checked against official daily prices. Details are at the top of `download_data.py` and `fast_model_spx500.py`. Check the sources' terms before you share the data publicly.

## Credit

Built on [RL_Agent_TradeSignal](https://github.com/AkkaradetB/RL_Agent_TradeSignal) by AkkaradetB: the original agent, the memory model and the first dashboard come from there.
