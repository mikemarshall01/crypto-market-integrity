# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# *Educational notes, tidied and shared freely. Illustrative, not production.*
#
# # Market-Abuse Detection in Crypto, Part 2: Pump-and-Dump, Graded Evaluation, and the Reviewer's View
#
# **The whole job in one sentence: knowing your detector works is harder than building it, and a detector whose precision and recall you cannot state is not a detector but a guess.** Part 1 built wash-trading and spoofing screens. This notebook builds a pump-and-dump detector, then makes evaluation itself the subject. It measures how much detection skill each scheme earns at each intensity level, what look-ahead leakage does to those numbers, and how a compliance reviewer would triage the resulting queue.
#
# **What we will cover**
# 1. Pump-and-dump and ramping: what it is and what it looks like
# 2. A labelled synthetic injection with the full P&D cycle
# 3. The same detector on real Binance hourly data
# 4. The graded injection study: vary intensity, measure precision and recall
# 5. The decision-time rule in full: honest vs subtly leaky vs flagrantly leaky
# 6. The compliance reviewer's ranked-alert view
#
# > **Data:** Binance public `klines` endpoint (`/api/v3/klines`), free and keyless, cached to `data/` as Parquet. These are *screening* instruments. An elevated score on real data is a lead for a human to investigate, not a finding. Nothing here accuses any venue or market participant of any wrongdoing.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import precision_recall_curve, average_precision_score

sys.path.append(str(Path.cwd().parent))
from src.data import get_klines
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig

def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. Pump-and-dump: manufactured demand sold into
#
# A group coordinates to manufacture the appearance of genuine demand, then sells its inventory at prices the real market would never have paid. The auction-room version is familiar. Two strangers bid a vase from fifty to two hundred pounds while the room watches, then vanish empty-handed after the hammer falls, leaving the buyer holding a fifty-pound vase. In crypto markets the strangers become a coordinating group: a Telegram channel, a block of wallet addresses, or a market maker with concentrated inventory. The auction room becomes the public order book and price tape.
#
# The mechanics vary from scheme to scheme, but the cycle almost always has three identifiable phases.
#
# - **The accumulation phase:** the coordinators quietly build a position over days or weeks, often in illiquid tokens where even modest buying nudges the price. Volumes are slightly elevated but not obviously so; prices drift gently higher.
# - **The pump phase:** a sudden, outsized burst of volume and price appreciation, often with coordinated social media alongside it. This phase lasts minutes to a few hours for small tokens, longer for more liquid ones. The key signal is abnormal returns measured over short windows.
# - **The dump phase:** retail buyers arrive, drawn by the price movement, and the coordinators sell heavily into the rising tide. Volume stays high but the buy/sell composition flips. The taker-buy fraction collapses from high to low within the same elevated-volume window, and price peaks and reverses. The price impact per unit of taker-buy volume is now large and negative.

# %% [markdown]
# **What the fingerprints must capture.** The three-phase structure leaves five observable signatures, each of which our detector will try to score.
#
# 1. **Abnormal return:** the price move over the detection window sits far outside its historical distribution, standardised by the rolling volatility at that time.
# 2. **Abnormal volume:** the same window's volume is far above the trailing baseline.
# 3. **Return-volume consistency (Amihud coherence):** genuine large moves are driven by large volume, and the relationship holds both ways. A pump can briefly print both, but the dump phase prints high volume with *negative* price impact, which is the contradiction. Concretely, the Amihud illiquidity ratio $|r_t| / V_t$ (return magnitude per unit of volume) spikes during the dump, when prices fall despite large sell volume hitting thin bids. Implementing this properly requires a multi-day rolling baseline, so it is left as an extension (see note below).
# 4. **Taker-buy fraction flip:** during the pump, aggressive buys dominate; during the dump, aggressive sells do. A window that spans both phases shows the fraction of taker-buy volume dropping sharply as price peaks, a signature a purely price-based screen would miss. (Full explanation of taker-buy fraction follows below.)
# 5. **Speed asymmetry:** in most genuine markets prices rise faster than they fall (the equity-market stylised fact; weaker but present in crypto too). A pump-and-dump reverses this locally: the move up happens faster than a normal rally of the same size, and the reversion is at least as fast. Measuring this correctly means comparing the bars-to-peak against the bars-to-trough within the same window, which needs an intra-episode peak-detection pass not yet implemented. Left as an extension (see note below).
#
# > **Extension note.** Signatures 3 and 5 (Amihud coherence and speed asymmetry) are left unimplemented in this notebook. Both need extra data structure. Amihud needs a stable multi-day baseline of the return-per-volume ratio before the episode begins; speed asymmetry needs sub-hourly tick data, or at minimum a rolling max-drawup / max-drawdown comparison within the window. The four features we *do* implement (return z, volume z, taker-buy z, and reversal) capture the most detectable parts of the cycle on hourly OHLCV data. A production system would add the other two.

# %% [markdown]
# ### The taker-buy fraction: a microstructure primer
#
# During the dump, aggressive sells dominate, yet the overall volume bar looks almost identical to the pump bar. That is the puzzle the taker-buy fraction solves: both phases can print the same total volume, yet they tell opposite stories about who is driving the market.
#
# Every trade on a limit-order-book exchange has two sides. A **maker** posts a resting limit order. A **taker** submits a market order (or an aggressive limit order) that matches against it. If you hit the ask (the best resting sell), you are a **taker-buyer**: you paid up to get in. If you hit the bid (the best resting buy), you are a **taker-seller**: you accepted a discount to get out in a hurry.
#
# The **taker-buy fraction** for a bar is:
#
# $$\text{tbf} = \frac{V_{\text{taker-buy}}}{V_{\text{total}}}$$
#
# where $V_{\text{taker-buy}}$ is the volume of base asset traded via buyer-initiated market orders and $V_{\text{total}}$ is total bar volume.
#
# Binance provides this directly: the `taker_base_asset_volume` field in the klines response is $V_{\text{taker-buy}}$. No Lee-Ready classification is needed; the exchange records it per trade at matching time.
#
# A **taker-buy fraction near 1.0** means almost all volume was aggressive buying: participants were willing to pay the ask rather than wait. That is the signature of urgent, directional demand, which coordinators manufacture during the pump. A **fraction near 0.0** means almost all volume was aggressive selling, which is the dump signature: coordinators unloading into the retail demand they created.

# %%
# --- SYNTHETIC: a genuine-ish price series and the P&D injection (illustrative) --
rng = np.random.default_rng(42)
T0 = pd.Timestamp("2026-01-05", tz="UTC")

def make_base_series(n_hours=720, p0=1.0, vol_per_h=0.008, seed=42):
    """A rough crypto-like base: geometric BM with jumps and stochastic volume."""
    rng = np.random.default_rng(seed)
    # Log-returns: normal-ish core plus occasional jump
    ret = rng.normal(0, vol_per_h, n_hours)
    jump_mask = rng.random(n_hours) < 0.015
    ret += jump_mask * rng.normal(0, 0.04, n_hours)
    price = p0 * np.exp(np.cumsum(ret))
    # Volume: correlated with |returns|, lognormal, some persistence
    log_vol_base = 2.5 + np.abs(ret) * 30 + rng.normal(0, 0.4, n_hours)
    log_vol = 0.8 * np.roll(log_vol_base, 1) + 0.2 * log_vol_base   # AR(1) smoothing
    volume = np.exp(log_vol)
    # Taker-buy fraction: persistent around 0.5 with slight upward bias in up-moves
    tbuy_base = 0.5 + 0.4 * (ret > 0).astype(float) - 0.3 * (ret < 0).astype(float)
    taker_buy_frac = np.clip(
        0.7 * np.roll(tbuy_base, 1) + 0.3 * tbuy_base + rng.normal(0, 0.05, n_hours),
        0.05, 0.95)
    times = pd.date_range(T0, periods=n_hours, freq="1h")
    return pd.DataFrame({
        "open_price": np.roll(price, 1),
        "close": price,
        "volume": volume,
        "taker_buy_frac": taker_buy_frac,
        "label": 0,        # 0 = clean, 1 = pump, 2 = dump
    }, index=times)


def inject_pump_dump(base, episodes, intensity=1.0, seed=99):
    """
    Splice pump-and-dump episodes into the base series.

    Each episode is (start_hour_offset, accum_h, pump_h, dump_h).
    intensity scales both the price ramp and the volume multiplier:
      0.2 = subtle (borderline detection), 1.0 = blatant, 0.5 = moderate.
    """
    rng = np.random.default_rng(seed)
    df = base.copy().reset_index().rename(columns={"index": "time"})
    for (t0_h, acc_h, pump_h, dump_h) in episodes:
        t0, t1 = t0_h, t0_h + acc_h + pump_h + dump_h
        if t1 > len(df):
            continue
        # --- accumulation: gentle drift upward, volume slightly elevated ---
        for i in range(t0, t0 + acc_h):
            df.loc[i, "close"] *= 1 + intensity * rng.uniform(0.001, 0.004)
            df.loc[i, "volume"] *= 1 + intensity * 0.5
            df.loc[i, "taker_buy_frac"] = np.clip(df.loc[i, "taker_buy_frac"] + intensity * 0.05, 0, 0.95)
            df.loc[i, "label"] = 1
        # --- pump: sharp price appreciation, heavy taker-buy volume ---
        for i in range(t0 + acc_h, t0 + acc_h + pump_h):
            df.loc[i, "close"] *= 1 + intensity * rng.uniform(0.02, 0.05)
            df.loc[i, "volume"] *= (1 + intensity * rng.uniform(2.0, 4.0))
            df.loc[i, "taker_buy_frac"] = np.clip(0.75 + intensity * 0.10 + rng.normal(0, 0.02), 0.5, 0.98)
            df.loc[i, "label"] = 1
        # --- dump: price reversal, aggressive selling, volume stays high ---
        pump_peak = df.loc[t0 + acc_h + pump_h - 1, "close"]
        for j, i in enumerate(range(t0 + acc_h + pump_h, t0 + acc_h + pump_h + dump_h)):
            frac = (j + 1) / dump_h
            df.loc[i, "close"] = pump_peak * (1 - intensity * 0.6 * frac) + rng.normal(0, 0.002)
            df.loc[i, "volume"] *= (1 + intensity * rng.uniform(1.0, 2.5))
            df.loc[i, "taker_buy_frac"] = np.clip(0.30 - intensity * 0.10 + rng.normal(0, 0.03), 0.02, 0.5)
            df.loc[i, "label"] = 2
    # Rebuild open prices and log-returns
    df["open_price"] = df["close"].shift(1).fillna(df["close"].iloc[0])
    df["log_ret"] = np.log(df["close"] / df["open_price"])
    df = df.set_index("time")
    return df

PD_EPISODES = [(72, 12, 6, 8), (200, 18, 8, 10), (350, 10, 5, 7), (480, 15, 9, 12)]
base = make_base_series(n_hours=720)
base["log_ret"] = np.log(base["close"] / base["open_price"])
synthetic = inject_pump_dump(base, PD_EPISODES, intensity=1.0)

n_pump = (synthetic["label"] == 1).sum()
n_dump = (synthetic["label"] == 2).sum()
n_clean = (synthetic["label"] == 0).sum()
print(f"Synthetic series: {len(synthetic)} hourly bars")
print(f"  Clean: {n_clean}   Pump: {n_pump}   Dump: {n_dump}   Episodes: {len(PD_EPISODES)}")

# %% [markdown]
# All four injected episodes appear together below. Each has three distinct phases visible across the three panels: the price action, the volume surge, and the taker-buy fraction flip. Reading all three panels together is the core skill of a reviewer.

# %%
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
c_map = {0: PALETTE["ink"], 1: PALETTE["green"], 2: PALETTE["red"]}

for phase, lbl, c in [(1, "pump", PALETTE["green"]), (2, "dump", PALETTE["red"])]:
    mask = synthetic["label"] == phase
    axes[0].fill_between(synthetic.index, synthetic["close"].min(),
                         synthetic["close"].max(), where=mask, alpha=0.18, color=c, label=lbl)
axes[0].plot(synthetic.index, synthetic["close"], color=PALETTE["ink"], linewidth=0.9)
axes[0].legend(loc="upper left")
panel(axes[0], "Price: the pump rises, the dump reverses (green / red shading)")

axes[1].bar(synthetic.index, synthetic["volume"], width=1/365,
            color=synthetic["label"].map(c_map))
panel(axes[1], "Volume: elevated in every phase, colour = label")

axes[2].plot(synthetic.index, synthetic["taker_buy_frac"], color=PALETTE["blue"],
             linewidth=0.9)
axes[2].axhline(0.5, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
panel(axes[2], "Taker-buy fraction: high in pump, low in dump")
axes[2].set_xlabel("Synthetic session time (UTC)")
gtitle(fig, "Four injected pump-and-dump episodes (synthetic data, illustrative)")
save(fig, "02_pd_synthetic.png"); plt.show()

# %% [markdown]
# > **Key takeaway.** Volume without a price-direction flip is news. Volume with a direction flip inside the same elevated window is a scheme.
#
# The taker-buy fraction swings from high (green) to low (red) across the phase boundary. In the price panel, each green (pump) window lifts price abruptly out of the slow accumulation drift; each red (dump) window pulls it back. The volume bars are tallest in the pump and dump phases, coloured to match. The structural signature is that the same elevated-volume window records both sides of the transaction, because the coordinators sell into the demand they manufactured. A screen that only watches price and volume together misses the flip.

# %% [markdown]
# ## 2. The pump-and-dump detector
#
# ### The robust z-score
#
# A volume spike of 50,000 BTC means nothing until you know whether 30,000 is normal for that hour. Every feature in this detector is therefore a ratio to its own recent history. That history must be computed from strictly past data, or the detector would already know the spike it is pretending to discover. The robust trailing z-score enforces both requirements.
#
# The **robust trailing z-score** at time $t$ for a scalar series $x_t$ is:
#
# $$z_t = \frac{x_t - \widetilde{x}_{t-1}}
#              {1.4826 \times \widetilde{\text{MAD}}_{t-1}}$$
#
# where:
#
# - $x_t$ is the raw value at bar $t$ (e.g. the 12-hour window log-return).
# - $\widetilde{x}_{t-1}$ is the **rolling median** of $x$ over the trailing window, evaluated up to and including bar $t-1$ (the `.shift(1)` in the code). Using bar $t-1$ rather than bar $t$ is the causality condition: the yardstick is computed strictly before the observation it scores.
# - $\widetilde{\text{MAD}}_{t-1}$ is the **rolling Median Absolute Deviation**, $\widetilde{\text{MAD}} = \text{median}(|x_i - \widetilde{x}|)$, again evaluated up to bar $t-1$.
# - The constant **1.4826** makes the MAD a consistent estimator of the standard deviation under a Gaussian assumption: for $X \sim \mathcal{N}(\mu, \sigma^2)$, $\mathbb{E}[\text{MAD}(X)] = \sigma / 1.4826$, so dividing by $1.4826 \times \text{MAD}$ recovers the same scale as a classical z-score. The advantage over the mean and standard deviation is that the median and MAD are not distorted by the very spike we are trying to detect.

# %% [markdown]
# ### The composite P&D score
#
# We aggregate the series into rolling windows and compute four features. Each is scored as a robust trailing z-score (median / MAD, strictly prior window, same code as Part 1), so the detector uses only information available at the decision moment.
#
# - $z_{\text{ret}}$: the window log-return standardised by its trailing distribution.
# - $z_{\text{vol}}$: total window volume against the trailing baseline.
# - $z_{\text{tbf}}$: signed taker-buy fraction imbalance z-score; positive means aggressive buys dominated.
# - $r_{\text{rev}}$: the **reversal flag**, set to 1 when the short-horizon return over the most recent few bars is the *opposite* sign to the window return (dump following pump), 0 otherwise.
#
# The **composite score** combines these four signals:
#
# $$\text{score}_t =
#     \underbrace{\frac{|z_{\text{ret},t}|_5 + {z_{\text{vol},t}}_5}{2}}_{\text{price+volume alarm}}
#   + \underbrace{0.5 \times |z_{\text{tbf},t}|_3}_{\text{flow tiebreaker}}
#   + \underbrace{1.0 \times r_{\text{rev},t}}_{\text{dump bonus}}$$
#
# The subscript notation $|x|_c$ means $\min(|x|, c)$: it clips the absolute value at $c$ so a single extreme outlier cannot dominate. Concretely:
#
# - $|z_{\text{ret},t}|_5$ clips the absolute return z-score at 5.
# - ${z_{\text{vol},t}}_5$ clips the volume z-score at 5 (volume z is always positive by construction, since we sum absolute volumes).
# - $|z_{\text{tbf},t}|_3$ clips the absolute taker-buy z-score at 3.
# - The weights 0.5 and 1.0 give the flow tiebreaker half the influence of the price-volume term. The reversal flag (a binary 0/1) adds a full point when it fires. That is intentionally strong, because a confirmed reversal is the most reliable dump signal in the set.
#
# **Why these weights?** They are calibrated to the synthetic injection study in Section 4. We chose weights that produce a well-separated score distribution -- clean bars near zero, event bars well above -- without over-fitting to a single episode. In a production system you would optimise them on a held-out labelled dataset.
#
# **A note on accumulation bars.** The ground truth below counts *all* labelled bars (accumulation, pump, and dump) as events (label != 0). The four features above are tuned to the pump and dump phases: they look for sharp spikes in volume, short-horizon returns, and taker-buy flips. The accumulation phase, by design, is subtle: volume drifts gently upward and price moves slowly. No feature here is sensitive to that pattern, so accumulation bars add to the recall denominator without adding corresponding score. The recall figures in Section 2 are therefore lower than they would be for a detector tuned to pump+dump bars alone. A proper accumulation feature would need a much longer rolling window (days, not hours) and a gentler threshold, ideally combined with order-book depth data.

# %%
def rolling_features(df, window=12, short=3):
    """
    Compute P&D features on a bar series.

    window : lookback horizon for the main features (hours)
    short  : short window for the reversal flag
    """
    ret = df["log_ret"]
    vol = df["volume"]
    tbf = df["taker_buy_frac"]

    def trailing_z(s, win=36, minp=24):
        med = s.rolling(win, min_periods=minp).median().shift(1)
        mad = s.rolling(win, min_periods=minp).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True).shift(1)
        return ((s - med) / (1.4826 * mad.replace(0, np.nan))).clip(-8, 8)

    win_ret = ret.rolling(window).sum()
    win_vol = vol.rolling(window).sum()
    short_ret = ret.rolling(short).sum()
    tbf_z = trailing_z(tbf, win=48, minp=24)

    z_ret = trailing_z(win_ret, win=72, minp=36)
    z_vol = trailing_z(win_vol, win=72, minp=36)

    # Reversal: short-horizon return is opposite sign to the window return
    reversal = ((win_ret > 0) & (short_ret < -0.5 * win_ret.rolling(72).std())).astype(float)

    score = (z_ret.abs().clip(0, 5) + z_vol.clip(0, 5)) / 2 \
            + 0.5 * tbf_z.abs().clip(0, 3) \
            + 1.0 * reversal

    return pd.DataFrame({
        "z_ret": z_ret,
        "z_vol": z_vol,
        "tbf_z": tbf_z,
        "reversal": reversal,
        "score": score,
        "win_ret": win_ret,
    })

F = rolling_features(synthetic, window=12, short=3)

# Ground truth: a bar is an "event" if it falls in a pump or dump window
truth = (synthetic["label"] != 0)

print(f"True event bars: {truth.sum()}, clean bars: {(~truth).sum()}")
print("\nMean feature values (clean vs event):")
feat_comp = F[["z_ret", "z_vol", "tbf_z", "reversal", "score"]].copy()
feat_comp["truth"] = truth
print(feat_comp.groupby("truth").mean().round(2)
      .rename(index={False: "clean", True: "event"}))

# %% [markdown]
# ### Concept chart: what rolling standardisation looks like
#
# The full detector runs on four features at once, so it helps to isolate the rolling z-score on a single series first, with one injected spike, to see the mechanics directly.
#
# The top panel shows a random walk with a single spike injected at bar 80. The orange band is the rolling median +/- 1.4826 * MAD over a 36-bar trailing window (the `.shift(1)` keeps the current bar out of the window). The bottom panel shows the resulting z-score: near zero for normal bars, jumping at the spike. The visual lesson is that the yardstick (orange band) is anchored on the pre-spike history, so the spike genuinely stands out rather than being absorbed into the mean.

# %%
# --- CONCEPT CHART: rolling z-score and MAD window on a toy series -----------
rng_toy = np.random.default_rng(7)
n_toy = 160
x_toy = pd.Series(rng_toy.normal(0, 1, n_toy), name="x")
# Inject one spike at bar 80
x_toy.iloc[80] = 8.0

win_toy = 36
med_toy = x_toy.rolling(win_toy, min_periods=10).median().shift(1)
mad_toy = x_toy.rolling(win_toy, min_periods=10).apply(
    lambda v: np.median(np.abs(v - np.median(v))), raw=True).shift(1)
band_upper = med_toy + 1.4826 * mad_toy
band_lower = med_toy - 1.4826 * mad_toy
z_toy = ((x_toy - med_toy) / (1.4826 * mad_toy.replace(0, np.nan))).clip(-8, 8)

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")

axes[0].plot(x_toy.index, x_toy, color=PALETTE["ink"], linewidth=0.9, label="series")
axes[0].plot(med_toy.index, med_toy, color=PALETTE["amber"], linewidth=1.4,
             label="rolling median (shift 1)")
axes[0].fill_between(med_toy.index, band_lower, band_upper,
                     color=PALETTE["amber"], alpha=0.18, label="+/- 1.4826 MAD")
axes[0].scatter([80], [x_toy.iloc[80]], color=PALETTE["red"], zorder=5, s=50,
                label="injected spike")
panel(axes[0], "Series with injected spike and rolling median/MAD band")
axes[0].legend(loc="upper left", fontsize=9)

axes[1].plot(z_toy.index, z_toy, color=PALETTE["blue"], linewidth=0.9)
axes[1].axhline(2.0, color=PALETTE["red"], linestyle="--", linewidth=0.9, label="z = 2.0")
axes[1].axhline(0.0, color=PALETTE["grey"], linestyle="--", linewidth=0.7)
axes[1].scatter([80], [z_toy.iloc[80]], color=PALETTE["red"], zorder=5, s=50)
panel(axes[1], "Resulting z-score: spike at bar 80 towers above the noise")
axes[1].legend(fontsize=9)
axes[1].set_xlabel("Bar index")

gtitle(fig, "How rolling MAD standardisation isolates a spike (toy series, illustrative)")
save(fig, "02_rolling_z_concept.png"); plt.show()

# %% [markdown]
# The orange band at bar 80 is anchored entirely on bars 44--79: none of the spike enters the yardstick. That is the `.shift(1)` in action. In the bottom panel, the z-score sits near zero for all normal bars and jumps well above 2.0 at the spike.
#
# **Remove the `.shift(1)` and the spike partly enters the rolling window**, which compresses the z-score at bar 80 and makes the spike look less unusual than it is. This is the look-ahead problem in miniature, and it is exactly what Section 5 measures at scale.

# %% [markdown]
# The next plot puts all four features alongside the composite score, with threshold-based alert counts printed below it. This is the clearest view of how each sub-signal contributes at intensity 1.0, before we grade intensity in Section 4.

# %%
THRESH = 1.8
alerts = F["score"] > THRESH
tp = int((alerts & truth).sum()); fp = int((alerts & ~truth).sum())
fn = int((~alerts & truth).sum())
prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)

fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, layout="constrained")

axes[0].plot(synthetic.index, synthetic["close"], color=PALETTE["ink"], linewidth=0.9)
for _, (t0_h, acc_h, pump_h, dump_h) in enumerate(PD_EPISODES):
    t0 = synthetic.index[t0_h]
    tp_end = synthetic.index[min(t0_h + acc_h + pump_h - 1, len(synthetic) - 1)]
    td_end = synthetic.index[min(t0_h + acc_h + pump_h + dump_h - 1, len(synthetic) - 1)]
    axes[0].axvspan(t0, tp_end, color=PALETTE["green"], alpha=0.15)
    axes[0].axvspan(tp_end, td_end, color=PALETTE["red"], alpha=0.15)
panel(axes[0], "Price (green = pump, red = dump)")

axes[1].plot(F.index, F["z_ret"], color=PALETTE["blue"], linewidth=0.9, label="return z")
axes[1].plot(F.index, F["z_vol"], color=PALETTE["amber"], linewidth=0.9, label="volume z")
axes[1].axhline(2, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
axes[1].legend(loc="upper left", fontsize=9)
panel(axes[1], "Return and volume z-scores (trailing robust)")

axes[2].plot(F.index, F["tbf_z"], color=PALETTE["teal"], linewidth=0.9)
axes[2].axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
panel(axes[2], "Taker-buy fraction z (high = aggressive buying)")

axes[3].plot(F.index, F["score"], color=PALETTE["ink"], linewidth=1.1)
axes[3].axhline(THRESH, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                label=f"threshold = {THRESH}")
axes[3].scatter(F.index[alerts], F["score"][alerts],
                color=PALETTE["red"], s=20, zorder=3)
axes[3].legend(loc="upper left", fontsize=9)
panel(axes[3], "Composite P&D score (dots = alerts)")
axes[3].set_xlabel("Synthetic session time (UTC)")

gtitle(fig, "Pump-and-dump detector: features and score (synthetic data, illustrative)")
save(fig, "02_pd_features.png"); plt.show()

print(f"\nAt threshold {THRESH}:  precision {prec:.2f}   recall {rec:.2f}")
print(f"True positives {tp}, false positives {fp}, false negatives {fn}")
print()
print("NOTE: recall is deliberately below 1.0 because accumulation bars (label=1)")
print("are included in the ground truth but the detector's features are tuned")
print("to the pump and dump phases. See the Section 2 note above.")

# %% [markdown]
# Return z and volume z spike together in every pump window. The taker-buy fraction z swings positive during the pump (aggressive buyers) and negative during the dump. The composite score crosses the threshold in each episode and mostly stays below it in clean periods, giving the printed precision and recall.
#
# Recall sits somewhat below 1.0 because accumulation bars (included in the ground truth) produce gentle, sub-threshold scores. That is the correct behaviour for this detector, not a bug.
#
# > **What to look for.** A **return z above +3 and a volume z above +2 in the same window** is the core P&D pump signal. Genuine news events also do this, which is why the taker-buy fraction is the tiebreaker: news tends to produce *persistent* buying, not a quick flip, while a P&D prints both sides. A **reversal flag** (price up over 12 hours but down over the last 3) scores the dump phase even after the volume z has fallen. On hourly bars with a 12-hour window, a well-constructed scheme scores above 2.5 reliably; subtle or slow ones may not, which is why Part 2 grades intensity.

# %% [markdown]
# ## 3. The real Binance data
#
# **The calibration baseline.** On a policed major-exchange tape, "normal elevated activity" needs a benchmark before a genuine scheme can be called distinguishable. The detector will likely miss the historical P&D events documented in the literature for these symbols: those events occurred in thinner, less-surveilled venues and smaller tokens. What we learn here is the baseline, not the finding.
#
# The identical pipeline runs on hourly klines for three symbols: **BTCUSDT** (the most liquid, most heavily surveilled pair, expected to read clean), **DOGEUSDT** (a meme major where coordinated activity has been documented in the academic literature), and **XRPUSDT** (a token with a significant regulatory history, useful for calibrating how genuine news spikes look versus manufactured demand).
#
# **Known event context**, symbol by symbol:
#
# - **BTCUSDT:** BTC is the most policed market in crypto. Expect a quiet score distribution with very few alerts. Any elevated alert is likely a genuine macro event (e.g. US ETF approval flows in January 2024, halving anticipation in April 2024) rather than a scheme: the taker-buy z will stay positive and no reversal will fire.
# - **DOGEUSDT:** DOGE has a documented history of social-media-coordinated pumps (Xu and Livshits 2019 identified DOGE repeatedly in their Telegram corpus; it also featured in 2021 Elon Musk tweet events). In this hourly history (2024-01-01 to mid-2026) on a major exchange, the detector will likely flag occasional spikes, but most will resolve to news or social sentiment rather than textbook P&D.
# - **XRPUSDT:** XRP has a significant regulatory history. The pivotal July 2023 US District Court ruling (that spot sales to retail were not securities) predates this 2024-01-01 to mid-2026 window, so its spike is not in the loaded data. What is in-window is the SEC appeal and subsequent proceedings through 2024, which produced genuine news-driven moves. Around those in-window news dates the detector should flag bars with high return z and high volume z but *without* a reversal, since genuine news events do not dump immediately. Those bars are useful for distinguishing news from schemes.

# %%
# --- REAL DATA: hourly klines for three symbols (keyless Binance, cached) ------
SYMBOLS = ["BTCUSDT", "DOGEUSDT", "XRPUSDT"]
kl = {sym: get_klines(sym, interval="1h", start="2024-01-01") for sym in SYMBOLS}
for sym, df in kl.items():
    span = (df.index[-1] - df.index[0]).days
    print(f"{sym}: {len(df):,} hourly bars, {df.index[0].date()} -> {df.index[-1].date()}"
          f" ({span} days)")

def to_bar_series(df):
    """Map Binance klines to the schema expected by rolling_features."""
    out = df[["open", "close", "volume", "taker_base"]].copy()
    out["log_ret"] = np.log(out["close"] / out["open"])
    out["taker_buy_frac"] = (out["taker_base"] / out["volume"].replace(0, np.nan)).clip(0.01, 0.99)
    return out

real = {sym: to_bar_series(kl[sym]) for sym in SYMBOLS}
RFeat = {sym: rolling_features(real[sym], window=12, short=3) for sym in SYMBOLS}

# %% [markdown]
# The three symbols' full hourly close histories appear below. Read them for regime context before the score distributions: knowing when major moves occurred helps interpret which bars generate the highest alert scores.

# %%
fig, axes = plt.subplots(len(SYMBOLS), 1, figsize=(10, 9), sharex=False,
                         layout="constrained")
for ax, sym in zip(axes, SYMBOLS):
    ax.plot(real[sym].index, real[sym]["close"], color=PALETTE["blue"], linewidth=0.8)
    panel(ax, f"{sym}: hourly close (Binance)")
axes[-1].set_xlabel("UTC time")
gtitle(fig, "Three symbols, hourly closes (Binance public klines, keyless)")
save(fig, "02_real_prices.png"); plt.show()

# %% [markdown]
# BTC's line shows the polished uptrend you expect from the most surveilled pair. DOGE shows occasional sharp spikes on a noisier base; these correspond to social-media events. XRP shows one or two abrupt step-changes at regulatory news dates. Locate any sharp move by date and cross-reference it with the score distributions below.

# %% [markdown]
# Next is the distribution of the composite score on real data for each symbol. This is the calibration view: a well-behaved distribution is right-skewed with a thin tail above the threshold.

# %%
# Distributions of the composite score on real data
fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
colors = [PALETTE["blue"], PALETTE["amber"], PALETTE["teal"]]
for ax, sym, c in zip(axes, SYMBOLS, colors):
    sc = RFeat[sym]["score"].dropna()
    ax.hist(sc, bins=50, color=c, alpha=0.85)
    ax.axvline(1.8, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    panel(ax, f"{sym}: score distribution")
    ax.set_xlabel("Composite P&D score")
    n_alert = int((sc > 1.8).sum())
    ax.annotate(f"alerts > 1.8: {n_alert}", xy=(0.98, 0.92),
                xycoords="axes fraction", ha="right", fontsize=9, color=PALETTE["red"])
gtitle(fig, "Score distribution on real data vs the alert threshold (red dashed)")
save(fig, "02_real_score_dist.png"); plt.show()

for sym in SYMBOLS:
    sc = RFeat[sym]["score"].dropna()
    top = RFeat[sym].nlargest(5, "score")[["score", "z_ret", "z_vol", "tbf_z", "reversal"]]
    print(f"\n{sym}: top five scoring hours (screening leads, NOT findings)")
    print(top.round(2).to_string())

# %% [markdown]
# The score distributions peak near zero on all three symbols and have thin right tails, with most of the probability mass below 1.0. If BTC shows many alerts above 1.8, the window is too short relative to BTC volatility; try widening `window` from 12 to 24 hours. DOGE and XRP have somewhat fatter tails than BTC, reflecting their greater volatility and sensitivity to social or regulatory events. The alert counts printed in red inside each panel are your live calibration: they change as new bars arrive.
#
# **Reading the top-five rows alongside the known event context.** For BTCUSDT, any top-five bar near the US spot ETF approval dates (January 2024) or the halving window (April 2024) is a genuine macro event, not a scheme. For XRP, top-five bars near the in-window 2024 SEC-proceedings news dates should show high z_ret and z_vol but tbf_z positive and reversal not fired. For DOGE, social-media events should produce a similar pattern; a true P&D would be distinguished by a reversal firing within hours.
#
# > **Key takeaway.** Calibrating on a policed tape shows you what honest elevated activity looks like. The screens earn their keep when pointed at thinner, less-surveilled markets; on majors they serve as the baseline.
#
# > **What to look for.** On a 500-bar window of hourly data for a policed major-exchange pair, expect roughly **0-5 alerts** above 1.8 for BTC. For DOGE or XRP expect **5-25 alerts** depending on the period. More than 50 alerts above 1.8 on a major pair suggests the threshold is too low or the window is too short for that symbol's baseline volatility. Zero alerts on DOGE across a full year would suggest the features are not sensitive enough.

# %% [markdown]
# ## 4. The graded injection study: how detection degrades with intensity
#
# ### Precision, recall, and the PR curve: intuition first
#
# The detector fires. Two questions follow. Is this alert worth opening a case for? And of all the real schemes in the data, how many did the detector catch? These are the only two that matter to a surveillance team, and they need different metrics.
#
# **The confusion matrix** maps every outcome into one of four cells:
#
# |                     | **Detector fires**     | **Detector silent**    |
# |---------------------|------------------------|------------------------|
# | **Real event bar**  | True Positive (TP)     | False Negative (FN)    |
# | **Clean bar**       | False Positive (FP)    | True Negative (TN)     |
#
# **Precision** answers the first question. Of every alert the compliance team receives, what fraction is worth opening a case for?
#
# $$\text{precision} = \frac{TP}{TP + FP}$$
#
# A precision of 0.20 means 4 out of 5 alerts are wasted work.
#
# **Recall** (also called sensitivity or the true-positive rate) answers the second. Of every real P&D episode that occurred, what fraction did the detector flag?
#
# $$\text{recall} = \frac{TP}{TP + FN}$$
#
# A recall of 0.50 means half of all schemes went undetected.

# %% [markdown]
# **Why not accuracy?** Accuracy ($\frac{TP + TN}{TP + TN + FP + FN}$) is misleading when events are rare. If only 3% of bars are event bars, a detector that never fires achieves 97% accuracy while catching nothing. Precision and recall expose this failure mode.
#
# **Why use PR curves rather than ROC curves?** A PR curve plots precision (y) against recall (x) as the detection threshold sweeps from high to low. When positives are rare (as market abuse is on a policed exchange), the large number of true negatives inflates the ROC curve's x-axis denominator, making even a weak detector look excellent. The PR curve avoids this because it is anchored to the base rate. Davis and Goadrich (2006, full citation in Further Reading) prove formally that a detector can have a high ROC area and a near-random PR curve at the same time. On surveillance data, always use PR.
#
# **Average Precision (AP)** is the area under the PR curve, computed as the weighted mean of precisions at each threshold where recall changes:
#
# $$\text{AP} = \sum_k (r_k - r_{k-1}) \times p_k$$
#
# where $r_k$ and $p_k$ are recall and precision at the $k$-th threshold. AP ranges from the **base rate** (the fraction of bars that are events, the score a random detector achieves) up to **1.0** (perfect detection). An AP equal to the base rate means the detector is no better than flagging bars at random.
#
# The chart below illustrates these ideas on a toy confusion matrix before we use AP on real injection data.

# %%
# --- CONCEPT CHART: precision/recall and PR curve intuition ------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

# Left panel: 2x2 confusion matrix diagram
ax_cm = axes[0]
ax_cm.set_xlim(0, 2); ax_cm.set_ylim(0, 2)
ax_cm.set_xticks([0.5, 1.5]); ax_cm.set_xticklabels(["Detector fires", "Detector silent"])
ax_cm.set_yticks([0.5, 1.5]); ax_cm.set_yticklabels(["Clean bar", "Real event"])
ax_cm.tick_params(axis="both", length=0)

# Fill the four quadrants
for (r, c, colour, label) in [
    (1, 0, PALETTE["green"],  "TP\nTrue Positive\n(caught it)"),
    (1, 1, PALETTE["red"],    "FN\nFalse Negative\n(missed it)"),
    (0, 0, PALETTE["amber"],  "FP\nFalse Positive\n(false alarm)"),
    (0, 1, PALETTE["grey"],   "TN\nTrue Negative\n(correctly silent)"),
]:
    rect = mpatches.FancyBboxPatch((c + 0.05, r + 0.05), 0.9, 0.9,
                                   boxstyle="round,pad=0.02",
                                   facecolor=colour, alpha=0.35, linewidth=0)
    ax_cm.add_patch(rect)
    ax_cm.text(c + 0.5, r + 0.5, label, ha="center", va="center", fontsize=9,
               color=PALETTE["ink"])

ax_cm.set_aspect("equal")
ax_cm.grid(False)
panel(ax_cm, "Confusion matrix: four outcomes")

# Right panel: stylised PR curves for a good and a poor detector
ax_pr = axes[1]
recall_vals = np.linspace(0, 1, 100)
# Good detector: stays high precision until high recall
prec_good = 1.0 / (1.0 + np.exp(8 * (recall_vals - 0.75)))
prec_good = np.clip(prec_good, 0.02, 1)
# Poor detector: close to the base rate line
base_rate = 0.08
prec_poor = base_rate + (1 - base_rate) * np.exp(-6 * recall_vals)
prec_poor = np.clip(prec_poor, base_rate, 1)
# Random baseline: flat at base rate
ax_pr.plot(recall_vals, prec_good, color=PALETTE["green"], linewidth=2.2,
           label="good detector (high AP)")
ax_pr.plot(recall_vals, prec_poor, color=PALETTE["red"], linewidth=2.2,
           label="poor detector (low AP)")
ax_pr.axhline(base_rate, color=PALETTE["grey"], linestyle="--", linewidth=1.0,
              label=f"random baseline (base rate = {base_rate:.0%})")
ax_pr.fill_between(recall_vals, prec_good, base_rate, alpha=0.10,
                   color=PALETTE["green"])
ax_pr.set_xlabel("Recall: fraction of real events caught")
ax_pr.set_ylabel("Precision: fraction of alerts that are real")
ax_pr.legend(fontsize=9)
panel(ax_pr, "PR curves: area = AP; random detector = flat at base rate")

gtitle(fig, "Precision-recall intuition (stylised, not from data)")
save(fig, "02_pr_concept.png"); plt.show()

# %% [markdown]
# The green curve earns its area by staying precise at high recall; the red curve barely rises above the dashed base-rate line. The confusion matrix on the left names the four outcomes; only TP (green, caught) and TN (grey, correctly silent) are good outcomes. The shaded green area is the AP of the good detector. Lowering the threshold moves every curve to the right (more recall, more false alarms, lower precision); raising it moves the curve left. Calibration means choosing the operating point on this curve that balances the compliance team's workload against the risk of missing schemes.

# %% [markdown]
# Now we run the injection study. The same four P&D episodes run at seven intensity levels, from 0.1 (barely distinguishable from noise) to 1.0 (blatant), and we collect the full precision-recall curve at each level. This answers the question a compliance team actually needs: at what injection intensity does our detector stop working?

# %%
# --- GRADED INJECTION STUDY --------------------------------------------------
INTENSITIES = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
results = {}

for intens in INTENSITIES:
    syn_i = inject_pump_dump(base, PD_EPISODES, intensity=intens, seed=42 + int(intens * 100))
    syn_i["log_ret"] = np.log(syn_i["close"] / syn_i["open_price"])
    taker_col = "taker_buy_frac" if "taker_buy_frac" in syn_i.columns else None
    Fi = rolling_features(syn_i, window=12, short=3)
    ti = (syn_i["label"] != 0)
    valid = Fi["score"].notna() & ti.notna()
    scores = Fi.loc[valid, "score"].values
    labels = ti.loc[valid].astype(int).values
    if labels.sum() < 5 or (1 - labels).sum() < 5:
        continue
    ap = average_precision_score(labels, scores)
    prec_c, rec_c, thresh_c = precision_recall_curve(labels, scores)
    results[intens] = {"ap": ap, "prec": prec_c, "rec": rec_c}
    print(f"intensity {intens:.2f}: AP = {ap:.3f}, true events = {labels.sum()}")

# %% [markdown]
# The next chart shows one PR curve per intensity level. Darker blue means higher intensity and a more detectable scheme. Each curve summarises the entire threshold sweep for that intensity; the AP printed in the legend is the area under it.

# %%
# Precision-recall curves, one per intensity level
fig, ax = plt.subplots(figsize=(8, 6))
cmap_vals = np.linspace(0.15, 0.9, len(INTENSITIES))
from matplotlib.cm import Blues
for i, (intens, res) in enumerate(sorted(results.items())):
    c = Blues(cmap_vals[i])
    ax.plot(res["rec"], res["prec"], linewidth=1.8, color=c,
            label=f"intensity {intens:.2f}  (AP={res['ap']:.2f})")
ax.axhline(0.5, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
ax.set_xlabel("Recall (fraction of event bars detected)")
ax.set_ylabel("Precision (fraction of alerts that are real events)")
ax.legend(loc="upper right", fontsize=9)
titled(ax, "Precision-recall curves by injection intensity",
       "Darker = more intense (more detectable). Synthetic data, illustrative.")
save(fig, "02_pr_curves.png"); plt.show()

# Summary table
print("\nGraded-intensity summary (Average Precision = area under PR curve):")
print(f"{'Intensity':>10}  {'Avg Precision':>14}")
for intens, res in sorted(results.items()):
    print(f"{intens:>10.2f}  {res['ap']:>14.3f}")

# %% [markdown]
# Intensity 1.0 (darkest) hugs the top-right corner. As intensity falls, the curves sag toward the lower-left, and the AP numbers in the legend fall with them. The grey dashed line at precision = 0.5 is not the random baseline (which equals the event base rate, typically around 0.15-0.20 for this injection). It is a rough operational guide: a curve that hugs or crosses it delivers less than half-useful precision at mid-range recall.

# %% [markdown]
# The next chart plots AP against intensity, making the degradation curve explicit. The red dashed line marks AP = 0.50, but the truly relevant reference is the base rate (the event fraction in the series), printed in the axis note. Schemes with AP below the base rate are no better than random detection.

# %%
# Plot AP vs intensity to show the degradation curve
aps = [(k, v["ap"]) for k, v in sorted(results.items())]
intens_vals, ap_vals = zip(*aps)

# Compute the base rate for reference
base_rate_label = (synthetic["label"] != 0).mean()

fig, ax = plt.subplots()
ax.plot(intens_vals, ap_vals, "o-", color=PALETTE["blue"], linewidth=2.0, markersize=7)
ax.axhline(0.5, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="AP = 0.50")
ax.axhline(base_rate_label, color=PALETTE["amber"], linestyle=":", linewidth=1.2,
           label=f"base rate = {base_rate_label:.2f} (random detector)")
ax.set_xlabel("Injection intensity"); ax.set_ylabel("Average precision (area under PR curve)")
titled(ax, "Detection degrades smoothly with lower intensity",
       "AP of base-rate = random detector; AP > 0.5 = operationally useful at that intensity.")
ax.legend()
save(fig, "02_ap_vs_intensity.png"); plt.show()

# %% [markdown]
# **The detector's practical floor is the intensity where the AP curve crosses 0.5.**
#
# The AP curve rises monotonically with intensity: as the scheme becomes more blatant, detection improves. At intensity 1.0 AP is around 0.78-0.80 (strong but not perfect, because accumulation bars dilute the denominator); at intensity 0.1 AP is near or below 0.5. There is typically a roughly linear degradation region across the middle intensities, then a cliff as the injection becomes indistinguishable from noise. The amber dotted line is the true random baseline: a detector that fires randomly at the event base rate achieves that AP for free.
#
# > **What to look for.** The intensity at which the AP curve crosses 0.5 is the practical detection threshold for this detector at this base-rate. Schemes below that intensity are essentially invisible; schemes above it can be caught with a precision that justifies the human triage cost. On hourly data with a 12-hour window and the features above, that threshold typically sits around intensity 0.10-0.20: the detector misses subtle, slow accumulation but catches sharp, short pumps of any significant size.
#
# > **Key takeaway.** Graded injection replaces "does the detector work?" (a yes/no question) with "how hard does the scheme need to be before the detector works?" (a number you can improve, communicate, and act on).

# %% [markdown]
# ## 5. The decision-time rule: honest vs leaky detection
#
# **The look-ahead problem deserves its own full section.** The point is not "be careful about look-ahead bias". It is stronger: a detector that uses even one future datum is not a detector at all, and the inflation in apparent performance this causes is large enough to turn a useless screen into an apparently excellent one. This section makes that concrete with numbers, not just warnings.
#
# We define three versions of the same P&D detector, differing only in how the trailing yardstick is computed.
#
# 1. **Honest (causal):** the rolling window is shifted one period forward, so at time *t* the detector sees only bars 1 to *t-1*. This is the only version that would work in a live surveillance system. Our `trailing_z` function already enforces it with `.shift(1)`.
# 2. **Subtly leaky:** the rolling window is not shifted, so the yardstick at time *t* includes bar *t* itself. This is the version a developer would write without thinking, and it is the most common error in published "detection" papers.
# 3. **Flagrantly leaky:** the yardstick is computed over a centred window that looks both backward and forward. This is unrealistic but illustrative: it shows the theoretical upper bound of look-ahead inflation.
#
# We run all three on the intensity-1.0 synthetic data (where we have clean ground truth) and compare their precision-recall curves side by side.

# %%
# --- HONEST vs LEAKY: the same detector, three ways to compute the yardstick ---

def trailing_z_version(s, win, minp, version="honest"):
    """
    Three leakage modes:
      honest  : yardstick ends at t-1 (shift(1)) -- the only version valid in real time
      leaky   : yardstick includes t itself (no shift) -- the commonest unintentional error
      flagrant: genuinely centred window, spanning win//2 bars into the future (center=True)
    """
    if version == "honest":
        med = s.rolling(win, min_periods=minp).median().shift(1)
        mad = s.rolling(win, min_periods=minp).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True).shift(1)
    elif version == "leaky":
        med = s.rolling(win, min_periods=minp).median()
        mad = s.rolling(win, min_periods=minp).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    elif version == "flagrant":
        # A genuinely centred window: pandas center=True places the current bar in the
        # middle of the window, so win//2 bars on either side are included.  This
        # directly injects future information into the yardstick.
        med = s.rolling(win, min_periods=minp, center=True).median()
        mad = s.rolling(win, min_periods=minp, center=True).apply(
            lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    return ((s - med) / (1.4826 * mad.replace(0, np.nan))).clip(-8, 8)


def pd_score_versioned(df, window=12, short=3, version="honest"):
    """P&D composite score with the specified yardstick version.

    The reversal flag's std() baseline is also version-gated so that all three
    versions have consistently matched causality:
      honest   -- std baseline ends at t-1 (shift(1))
      leaky    -- std baseline includes t (no shift)
      flagrant -- std baseline is centred (center=True, includes future bars)
    Without this gating all three versions receive the same contamination in the
    reversal flag, which wipes out the separation the section is designed to show.
    """
    ret = df["log_ret"]
    vol = df["volume"]
    tbf = df["taker_buy_frac"]

    win_ret = ret.rolling(window).sum()
    win_vol = vol.rolling(window).sum()
    short_ret = ret.rolling(short).sum()

    z_ret = trailing_z_version(win_ret, 72, 36, version)
    z_vol = trailing_z_version(win_vol, 72, 36, version)
    z_tbf = trailing_z_version(tbf, 48, 24, version)

    # Version-gate the reversal flag's volatility baseline to match the z-score version.
    if version == "honest":
        rev_std = win_ret.rolling(72, min_periods=36).std().shift(1)
    elif version == "leaky":
        rev_std = win_ret.rolling(72, min_periods=36).std()
    else:  # flagrant
        rev_std = win_ret.rolling(72, min_periods=36, center=True).std()

    reversal = ((win_ret > 0) & (short_ret < -0.5 * rev_std)).astype(float)
    score = (z_ret.abs().clip(0, 5) + z_vol.clip(0, 5)) / 2 \
            + 0.5 * z_tbf.abs().clip(0, 3) \
            + 1.0 * reversal
    return score


# Use intensity=1.0 synthetic series (already built as `synthetic`)
truth_arr = (synthetic["label"] != 0)
pr_results = {}
for version in ("honest", "leaky", "flagrant"):
    sc = pd_score_versioned(synthetic, version=version)
    valid = sc.notna() & truth_arr.notna()
    s, t = sc[valid].values, truth_arr[valid].astype(int).values
    if t.sum() < 5:
        continue
    ap = average_precision_score(t, s)
    prec_c, rec_c, _ = precision_recall_curve(t, s)
    pr_results[version] = {"ap": ap, "prec": prec_c, "rec": rec_c}
    print(f"{version:>10}: AP = {ap:.3f}")

# %% [markdown]
# The chart below overlays the three PR curves. All three are the same detector, the same features, the same data. The only difference is the timing of the rolling window used to compute the z-score yardstick.

# %%
version_colors = {"honest": PALETTE["green"], "leaky": PALETTE["amber"],
                  "flagrant": PALETTE["red"]}
fig, ax = plt.subplots(figsize=(8, 5))
for version, res in pr_results.items():
    ax.plot(res["rec"], res["prec"], linewidth=2.2,
            color=version_colors.get(version, PALETTE["ink"]),
            label=f"{version}  (AP={res['ap']:.2f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.legend()
titled(ax, "Look-ahead leakage: same detector, three yardstick timings",
       "Subtle leak (amber) matches honest (green); centred window (red) can compress rather than inflate scores.")
save(fig, "02_leakage.png"); plt.show()

# %% [markdown]
# **The counter-intuitive result: flagrant leakage lowers AP rather than raising it.**
#
# The printed AP numbers tell a more nuanced story than the naive "more future = more inflation" intuition.
#
# - **Honest vs subtly leaky:** the two APs are essentially identical. The subtly leaky version includes bar *t* in a 72-bar window, so a single bar contributes roughly 1/72 of the window's weight. The contamination exists but is too small to move the aggregate score meaningfully over a 720-bar series. This is the practically dangerous case: the code is wrong and the causality is broken, but the number looks fine, so the error goes unnoticed.
#
# - **Flagrant vs honest:** the flagrant centred-window AP is *lower*, not higher. A centred 72-bar window places the pump bar near the middle of the normalisation window, so the spike appears in **both** the numerator (the current observation) and the denominator (the baseline mean and MAD). The denominator absorbs the spike, so the z-score is compressed rather than inflated. The detector fires less confidently on the pump bars than the honest version does, and AP falls. The centred window is still causally broken -- it uses future bars -- but on this synthetic data it happens to hurt rather than help.
#
# Guard against the subtle leak by auditing every rolling window for the `.shift(1)` call. The performance number will not warn you. The direction of leakage is not guaranteed: a centred window can compress the z-score as easily as inflate it, so a high AP is not proof that the window is causal.
#
# > **Key takeaway.** An alert is only real if everything it used was available when it fired. Build the lag into the code, in the rolling window shift, not into a footnote. The subtle leak (no shift) is the most dangerous form, because the performance number looks identical to the honest version while the causality is silently broken.
#
# > **What to look for.** On a rolling 72-hour yardstick, a shift of one period (one hour here) is the difference between an honest and a leaky detector. The subtly leaky version is the one most developers would write: `s.rolling(72).median()` rather than `s.rolling(72).median().shift(1)`. One extra `.shift(1)` is the entire fix. Do not assume a high AP proves the window is causal; the centred-window result above shows leakage can suppress the score just as easily as inflate it.

# %% [markdown]
# ## 6. The compliance reviewer's ranked-alert view
#
# A skilled reviewer can scan the table and immediately separate genuine-news spikes (volume and return z both high, taker-buy z positive and stable, no reversal) from P&D signatures (same volume and return, but taker-buy z collapses or reversal fires). That separation is what every feature and score above was computed to enable.
#
# The standard delivery mechanism is a **ranked alert table**: alerts sorted descending by composite score, with sub-scores printed alongside so the reviewer can tell whether the high score came from volume, from price, from the taker-buy flip, or from the reversal signal. Each column has an obvious direction; the reviewer needs the sub-scores to triage in one glance, not just a composite number.
#
# We build two versions. One runs on the synthetic data, where we can verify accuracy. One runs on the real Binance data, where the table is a training exercise: we note what a reviewer would actually write against each alert. In the synthetic version, labels are printed in the rightmost column so you can check whether each alert is correct. On the real data that column is absent, replaced by a narrative note.

# %%
# --- THE RANKED ALERT TABLE --------------------------------------------------

def make_alert_table(df, features, threshold, sym_label, n_top=15):
    """Return a ranked DataFrame of the top alerts with the key sub-scores."""
    alerts = features[features["score"] > threshold].copy()
    alerts["price"] = df.loc[alerts.index, "close"]
    alerts["volume"] = df.loc[alerts.index, "volume"]
    if "label" in df.columns:
        alerts["truth"] = df.loc[alerts.index, "label"].map(
            {0: "clean", 1: "pump", 2: "dump"})
    alerts = alerts.sort_values("score", ascending=False).head(n_top)
    alerts.index.name = "time"
    return alerts


# Synthetic version (intensity 1.0, honest detector)
F_honest = rolling_features(synthetic, window=12, short=3)
tbl_synth = make_alert_table(synthetic, F_honest, threshold=1.8, sym_label="synthetic")
print("=== Synthetic ranked alerts (ground truth shown) ===")
cols = ["score", "z_ret", "z_vol", "tbf_z", "reversal", "truth"]
print(tbl_synth[[c for c in cols if c in tbl_synth.columns]].round(2).to_string())

# %% [markdown]
# Next is the real-data alert table for DOGEUSDT. This is a reviewer training exercise: there is no ground-truth column, so we read the feature pattern to judge each alert's likely cause.

# %%
# Real data: one symbol (DOGEUSDT), top 15 alerts
tbl_real = make_alert_table(real["DOGEUSDT"], RFeat["DOGEUSDT"], threshold=1.8, sym_label="DOGEUSDT")
print("\n=== DOGEUSDT ranked alerts (screening leads, NOT findings) ===")
cols_real = ["score", "z_ret", "z_vol", "tbf_z", "reversal", "price", "volume"]
print(tbl_real[[c for c in cols_real if c in tbl_real.columns]].round(3).to_string())

# %% [markdown]
# The next two charts plot the ranked alert tables as bar charts, with the sub-scores decomposed. This gives the reviewer a visual triage view. Tall bars in z_ret and z_vol with a positive tbf_z and no reversal mean news or an organic spike. Tall bars with reversal fired mean the P&D dump signature. Tall z_vol with low z_ret means possible wash trading, not P&D.

# %%
# Visualise the ranked alert table as a styled chart
def plot_alert_table(tbl, title, save_name, has_truth=False):
    n = min(len(tbl), 15)
    sub = tbl.head(n).reset_index()
    sub["time_str"] = sub["time"].dt.strftime("%m-%d %H:%M")

    score_cols = ["z_ret", "z_vol", "tbf_z", "reversal"]
    present = [c for c in score_cols if c in sub.columns]
    x = np.arange(n)
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for j, col in enumerate(present):
        vals = sub[col].clip(-5, 5)
        colors_bar = [PALETTE["red"] if v > 0 else PALETTE["blue"] for v in vals]
        ax.bar(x + j * width, vals, width, color=colors_bar, alpha=0.75, label=col)
    ax.plot(x + (len(present) - 1) * width / 2, sub["score"], "o-",
            color=PALETTE["ink"], linewidth=1.5, markersize=5, label="composite score", zorder=5)
    ax.axhline(0, color=PALETTE["grey"], linewidth=0.7)
    if has_truth and "truth" in sub.columns:
        for i, lbl in enumerate(sub["truth"]):
            ax.annotate(lbl, xy=(i + (len(present) - 1) * width / 2, sub["score"].iloc[i] + 0.1),
                        fontsize=7.5, ha="center", color=PALETTE["teal"])
    ax.set_xticks(x + (len(present) - 1) * width / 2)
    ax.set_xticklabels(sub["time_str"], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Feature z / score")
    ax.legend(loc="upper right", fontsize=9)
    titled(ax, title)
    fig.tight_layout()
    save(fig, save_name)
    plt.show()

plot_alert_table(tbl_synth, "Top alerts on synthetic data (truth labels shown)",
                 "02_alert_table_synth.png", has_truth=True)
plot_alert_table(tbl_real, "Top DOGEUSDT alerts (screening leads, not findings)",
                 "02_alert_table_real.png", has_truth=False)

# %% [markdown]
# Pump rows show positive z_ret and positive tbf_z; dump rows show negative z_ret, negative tbf_z, and reversal = 1. The reversal flag fires at the transition bar: the first bar where the dump has begun while the window return is still net-positive (win_ret > 0). By the time the deep dump bars dominate the top of the ranked queue, the window return is already negative, so the flag cannot fire and reversal reads 0.0 on most rows you will see here. Do not expect reversal = 1 on every dump row; expect it on at most one bar per episode, the transition bar.
#
# Clean bars, if any appear in the top 15, show z_ret and z_vol both elevated but no particular tbf_z pattern and no reversal.

# %% [markdown]
# Without a truth column, the feature pattern does the work. A bar with high z_ret and high z_vol but positive tbf_z and no reversal is a candidate genuine event (news, ETF flows, social-media event). A bar with the same z_ret and z_vol but with a fired reversal and a collapsed tbf_z is the closest this detector gets to flagging a potential scheme on real data; it warrants a news search at that timestamp. No bar in this table is a finding; every bar is a lead.
#
# > **What to look for in the reviewer's table.** The column signature that distinguishes a potential P&D dump from news is: **z_ret negative or reversing, z_vol high, tbf_z negative (sellers dominant), reversal = 1.** A row with all four firing is the highest-priority case for a human investigator. A row with high z_ret and high z_vol but tbf_z positive and reversal = 0 is more consistent with a news-driven move, and would typically be resolved quickly with a timestamp news search. On this multi-year hourly DOGEUSDT tape, expect 0-3 rows that show the potential dump pattern and 5-15 rows that resolve to news or organic volume.
#
# On the real DOGEUSDT table, read the alert times and search for news or social-media chatter at those timestamps. Coordinated activity at the same time as an elevated score is a case lead; the absence of any external corroboration suggests a false alert or genuine news. Either way a human judgment is required. This is the correct role for an automated screen.
#
# > **Key takeaway.** A ranked alert queue is the delivery mechanism that connects statistical detection to human judgment. Build it with enough information that the reviewer can immediately categorise the alert, and be honest about which category needs more evidence to resolve.

# %% [markdown]
# ### Open problem: accumulation detection
#
# The accumulation phase is the most consequential gap in this detector. It is where the scheme is still reversible, where the most evidence is generated, and where early detection would most benefit an investigation. The four features here are blind to it by design: they look for short-horizon spikes, and accumulation produces no such spike.
#
# A proper accumulation detector would need several things. A much longer rolling baseline (days to weeks, not 12-hour windows). A sensitive-but-gentle z-score threshold on volume alone, since price drift during accumulation may not exceed noise. Ideally order-book depth data, because a gradually thinning ask side is the canonical accumulation signature. And a multi-day hidden Markov model or change-point detector to separate the slow drift from intraday seasonality. That is a separate project. The three-phase P&D problem is not "mostly solved" by this notebook: the pump and dump phases are detectable, and the accumulation phase is an open problem worth stating clearly.

# %% [markdown]
# ## Further reading and resources
#
# Grouped by topic. Links checked June 2026; papers are cited with venue and year so
# they remain findable if a URL rotates.
#
# **Regulation: pump-and-dump and ramping**
# - Regulation (EU) 2023/1114 on markets in crypto-assets (MiCA), Title VI, Article 91
#   and Article 89: market manipulation definitions that cover pump-and-dump and
#   ramping explicitly.
#   https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R1114
# - ESMA (2024), "Guidelines on Market Abuse under MiCA", final report.
#   https://www.esma.europa.eu/sites/default/files/2024-03/ESMA70-460-5487_Final_Report_on_MiCA_market_abuse_guidelines.pdf
# - US CFTC (2022), Enforcement Advisory on fraud and manipulation in digital asset spot
#   markets. https://www.cftc.gov/PressRoom/PressReleases/8644-22
# - Xu, J. and Livshits, B. (2019), "The Anatomy of a Cryptocurrency Pump-and-Dump
#   Scheme", *Proceedings of the 28th USENIX Security Symposium*. Empirical anatomy of
#   600+ P&D events using Telegram-channel data. Widely cited as the foundational
#   reference for crypto P&D detection.
#   https://www.usenix.org/conference/usenixsecurity19/presentation/xu-jiahua
#
# **Wash trading and market authenticity**
# - Cong, L. W., Li, X., Tang, K. and Yang, Y. (2023), "Crypto Wash Trading",
#   *Management Science* 69(11). The landmark study using Benford, size clustering and
#   tail analysis across dozens of exchanges.
#   https://www.nber.org/papers/w30783
# - Aloosh, A. and Li, J. (2024), "Direct Evidence of Bitcoin Wash Trading",
#   *Management Science*. Uses leaked internal exchange data.
#   https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3362153
#
# **Spoofing and market microstructure**
# - Cartea, A., Jaimungal, S. and Penalva, J. (2015), *Algorithmic and High-Frequency
#   Trading*, Cambridge University Press. The standard graduate text for book dynamics,
#   order-flow persistence and the microstructure concepts behind the spoofing detector.
# - Kyle, A. S. (1985), "Continuous Auctions and Insider Trading", *Econometrica* 53(6),
#   1315-1335. The foundational model of how informed flow moves prices.
#   https://doi.org/10.2307/1913210
# - Amihud, Y. (2002), "Illiquidity and stock returns: cross-section and time-series
#   effects", *Journal of Financial Markets* 5(1). The impact-per-volume ratio used to
#   distinguish genuine volume from wash volume. The extension of this ratio to the
#   return-volume consistency feature (fingerprint 3 above) is a natural next step.
#   https://doi.org/10.1016/S1386-4181(01)00024-6
#
# **Detection methodology and evaluation**
# - Davis, J. and Goadrich, M. (2006), "The relationship between precision-recall and
#   ROC curves", *Proceedings of ICML 2006*. Why precision-recall curves are preferred to
#   ROC curves when positive events are rare (as abuse is on policed venues).
#   https://dl.acm.org/doi/10.1145/1143844.1143874
# - Flach, P. and Kull, M. (2015), "Precision-recall-gain curves: PR analysis done
#   right", *NeurIPS 2015*. Extension of the framework to multi-class settings.
#   https://papers.nips.cc/paper/2015/hash/33e8075e9970de0cfea955afd4644bb2-Abstract.html
# - Scikit-learn documentation, "Model evaluation: quantifying the quality of
#   predictions". The authoritative reference for `precision_recall_curve` and
#   `average_precision_score` used in this notebook.
#   https://scikit-learn.org/stable/modules/model_evaluation.html
#
# **Tools and data**
# - Binance spot API documentation (klines, aggTrades, depth):
#   https://developers.binance.com/docs/binance-spot-api-docs
# - pandas documentation: https://pandas.pydata.org/docs/
# - NumPy documentation: https://numpy.org/doc/stable/

# %% [markdown]
# ## Recap
#
# The detector turns the three-phase P&D cycle into four rolling features (return z, volume z, taker-buy fraction z, and the reversal flag), each scored against a strictly causal yardstick, then runs on real Binance hourly data for three symbols. The rolling z-score concept chart made the `.shift(1)` rule visual: the yardstick at bar 80 is anchored entirely on bars 44--79, so the spike stands out rather than being absorbed.
#
# The evaluation framework did its main work in two experiments. The graded injection study replaced the binary "does it work?" with precision-recall curves across seven intensity levels, giving an honest picture of where the detector begins to lose the signal. The leakage experiment showed, with numbers rather than warnings, that a flagrantly leaky centred window can lower AP rather than inflate it, and that the subtle one-step leak is the dangerous case precisely because the performance number looks identical to the honest version.
#
# **What this notebook does not solve.** The accumulation phase is the most important gap: it is detectable in principle but requires longer windows, depth data, and a different model class entirely. The Amihud return-volume consistency feature and the speed asymmetry feature are identified as useful extensions but not implemented; both require additional data engineering. And the real-data section calibrates on major liquid pairs, not the micro-cap tokens where most documented P&D schemes occur.
#
# Taken with Part 1, the two notebooks cover the three classic market-abuse schemes in crypto. Each detector is built on synthetic labelled data where performance can be scored honestly, calibrated on real Binance data, and measured for both detection capability and its limits. The limits are the point: a screen whose thresholds, operating-point, and degradation curve you understand is a professional instrument; one you only know is "good on the training set" is a guess with a chart attached.
