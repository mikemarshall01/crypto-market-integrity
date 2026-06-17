"""Free market data from Binance public REST endpoints (no API key required).

Three endpoints, all public and keyless:

- ``/api/v3/klines``     candles (OHLCV), history back to listing date
- ``/api/v3/aggTrades``  the public trade tape, paginated by aggregate trade id
- ``/api/v3/depth``      a snapshot of the visible order book

Everything fetched is cached to ``data/`` as Parquet, so a notebook re-run is
instant and runs offline from the committed fixtures. The ``.env`` pattern is supported
for consistency with the other repos in the handbook (some of which DO need keys),
but THIS module needs none. ``BINANCE_BASE_URL`` can point at a regional mirror
(e.g. https://data-api.binance.vision) if the default host is unavailable.
"""
from __future__ import annotations
import os
import time
from pathlib import Path

import pandas as pd
import requests

BINANCE = os.environ.get("BINANCE_BASE_URL", "https://api.binance.com")
_KLINES = f"{BINANCE}/api/v3/klines"
_AGG = f"{BINANCE}/api/v3/aggTrades"
_DEPTH = f"{BINANCE}/api/v3/depth"
_CACHE = Path(__file__).resolve().parent.parent / "data"
_CACHE.mkdir(exist_ok=True)

_KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
          "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]


def get_klines(symbol: str, interval: str = "1h", start: str = "2024-01-01",
               end: str | None = None, use_cache: bool = True) -> pd.DataFrame:
    """OHLCV history for ``symbol`` (e.g. 'BTCUSDT') indexed by UTC open time.

    Paginates the 1000-row Binance limit and caches to Parquet. Also returns the
    candle trade count and taker-buy volume, both useful for integrity work.
    """
    cache = _CACHE / f"{symbol}_{interval}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int((pd.Timestamp(end, tz="UTC") if end
                  else pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
    rows: list = []
    cursor = start_ms
    while cursor < end_ms:
        r = requests.get(_KLINES, params=dict(symbol=symbol, interval=interval,
                         startTime=cursor, limit=1000), timeout=15)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        cursor = batch[-1][6] + 1              # next ms after last close_time
        if len(batch) < 1000:
            break
        time.sleep(0.15)                        # be polite to the public endpoint
    df = pd.DataFrame(rows, columns=_KCOLS)
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_base"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    df = df.set_index("date")[["open", "high", "low", "close", "volume",
                               "quote_volume", "trades", "taker_base"]]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_parquet(cache)
    return df


def get_agg_trades(symbol: str, n_trades: int = 50_000,
                   use_cache: bool = True) -> pd.DataFrame:
    """The most recent ``n_trades`` aggregate trades for ``symbol``, oldest first.

    An *aggregate* trade groups the fills of one taker order at one price, so each
    row is one aggression event: price, quantity, time (ms) and which side was the
    maker. Paginates backwards from the latest trade id in blocks of 1000.
    """
    cache = _CACHE / f"{symbol}_aggtrades.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    r = requests.get(_AGG, params=dict(symbol=symbol, limit=1000), timeout=15)
    r.raise_for_status()
    batch = r.json()
    rows = list(batch)
    while len(rows) < n_trades and batch:
        first_id = batch[0]["a"]
        from_id = max(first_id - 1000, 0)
        if from_id >= first_id:
            break
        r = requests.get(_AGG, params=dict(symbol=symbol, fromId=from_id,
                         limit=min(1000, first_id - from_id)), timeout=15)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows = batch + rows
        if from_id == 0:
            break
        time.sleep(0.1)
    df = pd.DataFrame(rows).rename(columns={
        "a": "trade_id", "p": "price", "q": "qty", "T": "time", "m": "buyer_is_maker"})
    df["price"] = df["price"].astype(float)
    df["qty"] = df["qty"].astype(float)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = (df[["trade_id", "time", "price", "qty", "buyer_is_maker"]]
          .drop_duplicates("trade_id").sort_values("trade_id").reset_index(drop=True))
    df.to_parquet(cache)
    return df


def poll_depth(symbol: str, seconds: int = 120, every: float = 1.5,
               levels: int = 20, use_cache: bool = True) -> pd.DataFrame:
    """Poll the visible order book every ``every`` seconds for ``seconds`` seconds.

    Returns one row per snapshot with flattened columns ``bid_px_i / bid_sz_i /
    ask_px_i / ask_sz_i`` for i in 0..levels-1 (level 0 = best). This is the only
    way to watch the book with free keyless REST; it sees the book in low
    resolution (snapshots, not order-by-order messages), a limitation the
    notebook discusses honestly.
    """
    cache = _CACHE / f"{symbol}_depth_poll.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    snaps = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        t0 = time.time()
        try:
            r = requests.get(_DEPTH, params=dict(symbol=symbol, limit=levels),
                             timeout=10)
            r.raise_for_status()
            book = r.json()
            row: dict = {"time": pd.Timestamp.now(tz="UTC")}
            for i, (px, sz) in enumerate(book["bids"][:levels]):
                row[f"bid_px_{i}"], row[f"bid_sz_{i}"] = float(px), float(sz)
            for i, (px, sz) in enumerate(book["asks"][:levels]):
                row[f"ask_px_{i}"], row[f"ask_sz_{i}"] = float(px), float(sz)
            snaps.append(row)
        except requests.RequestException:
            pass                                # skip a failed snapshot, keep polling
        time.sleep(max(0.0, every - (time.time() - t0)))
    df = pd.DataFrame(snaps).set_index("time")
    df.to_parquet(cache)
    return df
