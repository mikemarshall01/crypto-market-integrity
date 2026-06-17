# Crypto Market Integrity: Wash Trading, Spoofing, and Pump-and-Dump Detection

A hands-on, **free-data** walkthrough of the three classic market-abuse patterns in
crypto: wash trading (fake volume), spoofing (fake intent), and pump-and-dump
(manufactured demand). Each detector is calibrated on synthetic labelled data before
being pointed at the real Binance public tape, and evaluation is taken seriously:
precision-recall curves, a graded injection study, and an explicit look-ahead leakage
experiment. Written to be read as much as run.

Built on free Binance public endpoints (`klines`, `aggTrades`, `depth`) with **no API
key required**. Part of a wider crypto-quant handbook.

## About

These notebooks began as my own notes while I taught myself how the classic market-abuse
patterns in crypto are detected: wash trading, spoofing and pump-and-dump. I have tidied and
organised them and put them online freely, in the hope that they are useful to others
working through the same concepts. The emphasis is on explaining the ideas clearly, on free
and public data. This is educational and illustrative work rather than production code or
formal research, and any figures are there to illustrate the method rather than to report
results. It is freely available under the MIT licence. Feedback and corrections are welcome.
Provided as is, for educational use, with no warranty.

---

## What you will learn

| Concept | What it is | Where |
|---|---|---|
| **Wash trading** | trades with no change in beneficial ownership; volume that does no work | NB 1, §2-3 |
| **Four wash fingerprints** | volume-impact incoherence, repeated sizes, Benford deviation, ping-pong alternation | NB 1, §2 |
| **Spoofing and layering** | displayed intent that evaporates unexecuted; the depth imbalance and wall signals | NB 1, §4-5 |
| **Evaporation without execution** | the book-side signature that separates a cancel from a fill | NB 1, §4-5 |
| **Robust trailing z-scores** | median/MAD standardisation against a strictly prior window; why the `.shift(1)` matters | NB 1, §2 |
| **Pump-and-dump anatomy** | three-phase cycle: accumulation, pump, dump; five observable fingerprints | NB 2, §1-2 |
| **Taker-buy fraction** | how the side composition of volume flips across the scheme phases | NB 2, §2 |
| **Graded injection** | vary scheme intensity from subtle to blatant; measure where detection fails | NB 2, §4 |
| **Precision-recall curves** | the right evaluation metric when abuse is rare; average precision as a summary | NB 2, §4 |
| **Look-ahead leakage** | how one missing `.shift(1)` manufactures spurious detection skill | NB 2, §5 |
| **Compliance reviewer view** | the ranked alert table a human team would actually consume | NB 2, §6 |

Every concept reappears in the wider handbook.

## Example output

Each notebook produces roughly ten charts. A typical run on free Binance data (no
key, run from committed fixtures) looks like this:

| | |
|---|---|
| ![Wash tape: price and volume](assets/01_wash_tape.png) | ![Wash fingerprints: sizes, timing, Benford](assets/01_wash_fingerprints.png) |
| ![P&D synthetic injection](assets/02_pd_synthetic.png) | ![Precision-recall by intensity](assets/02_pr_curves.png) |
| ![Leakage: honest vs leaky vs flagrant](assets/02_leakage.png) | ![Ranked alert table](assets/02_alert_table_synth.png) |

> Charts above show illustrative synthetic data and real public Binance data. Nothing
> here constitutes a finding of abuse; the real-data results are calibration baselines
> on heavily surveilled majors, where the expected result is a clean read.

## Data

- **Source:** Binance public REST endpoints (`/api/v3/klines`, `/api/v3/aggTrades`,
  `/api/v3/depth`), all free and keyless.
- **What each notebook fetches:** Notebook 1 pulls roughly 60,000 aggregate trades each
  for BTCUSDT and DOGEUSDT (the public trade tape) and polls the BTCUSDT order book for
  two minutes. Notebook 2 pulls hourly OHLCV klines for BTCUSDT, DOGEUSDT and XRPUSDT
  from 2024.
- **Caching:** the `data/` Parquet fixtures are committed, so the notebooks run offline
  with no key on a fresh clone. The loaders are cache-first: they read the committed
  Parquet and only fetch from Binance if the cache is absent. Binance returns HTTP 451
  from many cloud/CI IP ranges, so a live re-fetch is not always reproducible.

## Run it

```bash
git clone <this-repo> && cd crypto-market-integrity
python3 -m venv .venv && source .venv/bin/activate

# If python3 -m venv reports "ensurepip is not available" (some minimal Ubuntu / WSL
# setups), either install the system package:   sudo apt install -y python3-venv python3-pip
# or bootstrap pip into the venv directly:       curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python

pip install -r requirements.txt

# No API key needed.

# Option A: open the notebooks interactively
jupyter notebook

# Option B: re-run headless from the .py sources (jupytext keeps .py and .ipynb in sync)
jupytext --to notebook notebooks/01_wash_trading_and_spoofing.py
jupytext --to notebook notebooks/02_pump_and_dump_and_eval.py
jupyter nbconvert --to notebook --execute --inplace notebooks/01_wash_trading_and_spoofing.ipynb --ExecutePreprocessor.timeout=1800
jupyter nbconvert --to notebook --execute --inplace notebooks/02_pump_and_dump_and_eval.ipynb --ExecutePreprocessor.timeout=1800
```

## Structure

```
crypto-market-integrity/
├── notebooks/
│   ├── 01_wash_trading_and_spoofing.ipynb    # wash + spoof walkthrough (executed, charts inline)
│   ├── 01_wash_trading_and_spoofing.py       # same notebook as a readable .py (jupytext)
│   ├── 02_pump_and_dump_and_eval.ipynb       # P&D, graded eval, leakage, reviewer view
│   └── 02_pump_and_dump_and_eval.py          # same notebook as a readable .py (jupytext)
├── src/
│   ├── data.py     # free Binance fetcher: klines, aggTrades, depth (all keyless, cached)
│   └── style.py    # shared house chart style (consistent look across the handbook)
├── assets/         # rendered charts (committed, so they show in this README)
├── data/           # committed Parquet fixtures (run offline; Binance 451s many CI IPs)
├── requirements.txt
└── .env.example    # no key needed; BINANCE_BASE_URL override only
```

## Caveats

This is an **educational** example, not investment advice and not an accusation of any
market participant or venue. The screens measure deviation from a statistically defined
"normal"; an elevated score is a lead for human review, not a finding. The real-data
runs target heavily surveilled liquid majors on Binance, where the expected result is a
clean read, precisely so that you can calibrate your eye on normal before pointing the
screens elsewhere.

Practical limits: the order-book spoofing detector operates on polled snapshots (~1.5s
cadence), not on order-by-order message data; real spoofing operates at millisecond
timescales and is largely invisible to snapshot polling. The pump-and-dump detector
works on hourly bars, which means it would detect the pump phase only after several
hours of elevated activity; a sub-hourly version would need finer data. Both are
honestly documented inside the notebooks.

## Licence

MIT.
