# Data fixtures

Cached public Binance market data, committed so the notebooks run offline with no API key
(Binance returns HTTP 451 from many cloud/CI IP ranges, so a live fetch is not always
reproducible):

- `BTCUSDT_1h.parquet`, `DOGEUSDT_1h.parquet`, `XRPUSDT_1h.parquet` -- hourly OHLCV klines.
- `BTCUSDT_aggtrades.parquet`, `DOGEUSDT_aggtrades.parquet` -- aggregated-trade tapes.
- `BTCUSDT_depth_poll.parquet` -- a short order-book depth poll.

The loaders in `src/data.py` are cache-first and only fetch if a file is missing. Public market
data; derived OHLCV and trade data only.
