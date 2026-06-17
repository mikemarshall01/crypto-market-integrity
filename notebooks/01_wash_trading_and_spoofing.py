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
# # Market-Abuse Detection in Crypto, Part 1: Wash Trading and Spoofing
#
# **The whole job in one sentence: market abuse is theatre, and theatre leaves
# fingerprints, so detection means learning exactly what honest trading looks like
# and measuring how far today's tape sits from it.** By the end of this notebook you
# will have built two working abuse detectors with free Binance data and no API key.
# One detects wash trading (fake volume); one detects spoofing (fake intent). We
# calibrate each on synthetic data where we injected the abuse ourselves, so every
# trade is perfectly labelled, then point the same detector at the real public tape
# and order book. Every concept follows the same arc: a plain-English picture first,
# then a labelled synthetic dataset to train your eye, then the same detector on real
# data with its limits stated plainly.
#
# Short **Key takeaway** callouts mark the lines worth remembering. **What to look
# for** callouts name the figures and thresholds that matter, with a sense of what
# good, bad and borderline look like. If you only skim, read those.
#
# **What we will cover**
# 1. The surveillance problem: what an integrity analyst actually does
# 2. Wash trading: volume without economic substance, and its four fingerprints
# 3. The same wash screens on the real Binance tape
# 4. Spoofing and layering: displayed intent that vanishes when tested
# 5. The same spoof screens on a real order book, with the resolution caveat stated
#    honestly
# 6. The decision-time rule, previewed (Part 2 gives it a full treatment)
#
# A **Further reading and resources** section at the end collects the regulations,
# papers and case law behind every technique used here. Part 2
# (`02_pump_and_dump_and_eval`) covers pump-and-dump schemes, a graded
# injection study with precision-recall curves, and the compliance reviewer's view.
#
# > **Data:** Binance public endpoints (`klines`, `aggTrades`, `depth`), free and
# > keyless, cached to `data/` as Parquet. **One framing rule for the whole notebook:**
# > these are *screening* instruments. An elevated metric on real data is a lead for a
# > human to investigate, never a finding of abuse, and nothing here accuses any venue
# > or trader of anything. The majors we examine are heavily surveilled, so a clean
# > read is the expected result, and that is the point: you calibrate your eye on
# > normal so that abnormal stands out elsewhere.

# %%
# --- Setup -------------------------------------------------------------------
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path.cwd().parent))          # so we can import src/
from src.data import get_agg_trades, poll_depth
from src.style import use_house_style, PALETTE, titled

warnings.filterwarnings("ignore")
use_house_style()
ASSETS = Path.cwd().parent / "assets"; ASSETS.mkdir(exist_ok=True)
def save(fig, name): fig.savefig(ASSETS / name); return fig

# Title helpers for MULTI-PANEL grids. House rule: the title+subtitle stack
# (titled) is only for full-width single charts; small subplots get ONE short
# title each, with any shared context in the figure suptitle.
def panel(ax, title): ax.set_title(title, loc="left", fontsize=11)
def gtitle(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")

# %% [markdown]
# ## 1. The surveillance problem
#
# **A market-integrity analyst is a smoke-alarm engineer, not a detective.** The
# detective arrives after the fire, with unlimited time and the whole story. The
# analyst's systems must ring *during* the event. They use only what is observable at
# that moment, watch thousands of instruments at once, and must not ring so often that
# everyone stops listening. That last constraint matters as much as the first two: an
# alarm nobody trusts protects nobody. Part 2 makes this quantitative, with
# precision-recall curves and a ranked alert queue.
#
# The three schemes in this pair of notebooks are the classics. Each one fakes a
# different signal that honest markets rely on:
#
# - **Wash trading** fakes *activity*: trades with no change in beneficial ownership,
#   so the printed volume overstates real interest.
# - **Spoofing** fakes *intent*: orders displayed to move others, cancelled before
#   they can be filled.
# - **Pump-and-dump** (Part 2) fakes *demand*: a coordinated ramp that manufactures
#   the appearance of a rally to sell into.
#
# Why synthetic data first, every time? Two reasons, and they are different. The first
# is *pedagogy*: you cannot recognise a fingerprint you have never seen cleanly, and
# real abuse on a policed venue is rare, subtle and unlabelled. The second is *ground
# truth*: a detector's precision and recall are only computable when you know which
# observations truly are abuse, and the only way to know is to have injected it
# yourself. Every synthetic dataset below is labelled as illustrative, and every
# injected pattern is documented in the code that builds it.
#
# > **Key takeaway.** Detection is a measurement problem with a budget: catch the
# > theatre, using only decision-time information, at a false-alarm rate a human team
# > can actually triage.

# %% [markdown]
# ## 2. Wash trading: volume without substance
#
# Two friends run a market stall. All morning, one "buys" a vase from the other for
# twenty pounds, then sells it straight back for the same twenty pounds: the same
# banknote shuttling back and forth. By noon the till roll shows hundreds of
# transactions and thousands of pounds of turnover, yet the stockroom and both wallets
# are exactly as they started. That is wash trading: **trades with no change in
# beneficial ownership, manufactured so that the printed activity misleads whoever
# reads it.** To a passer-by, the stall looks like the busiest in the market, and
# busyness attracts real customers.
#
# In crypto the till roll is the public trade tape, and the motives are concrete.
# Volume-ranking sites drive listings and fees, exchanges have rewarded "trading
# mining", token teams buy fake liquidity to attract real listings, and NFT markets
# wash to inflate floor prices. The landmark academic result (Cong, Li, Tang and Yang,
# in the further reading) estimated that on many unregulated exchanges a *majority* of
# reported volume failed basic statistical authenticity tests, while regulated venues
# largely passed. The Bitwise presentation to the SEC in 2019 made the same point so
# vividly that it reshaped how index providers source crypto prices.
#
# **The four fingerprints.** The stall scene contains every signature we will measure:
# - **Volume without impact.** Hundreds of "sales" and the vase's price never moves,
#   because no real buyer was ever outbid. Genuine volume consumes liquidity and moves
#   price; wash volume does not. (Microstructure veterans will recognise the inverse
#   of the Amihud illiquidity ratio.)
# - **Repeated sizes.** The same vase, the same twenty pounds, all morning. Robots
#   recycling the same notional print the same size again and again, whereas genuine
#   crowds produce a heavy-tailed mess of sizes.
# - **Machine-regular timing.** The friends pass the note on a comfortable rhythm.
#   Genuine arrivals cluster and gap like any crowd; a wash loop runs on a metronome.
# - **Ping-pong alternation.** Buy, sell, buy, sell, strictly alternating, because the
#   same inventory must shuttle back and forth. Genuine order flow is *persistent*
#   (buyers beget buyers) and alternates far less.
#
# The synthetic tape below injects all four fingerprints, with labels marking exactly
# which trades are wash. Part 2 grades injection intensity from blatant down to
# near-invisible and measures what detection costs as the signal fades.

# %%
# --- SYNTHETIC: a genuine tape with wash episodes injected (illustrative) -----
rng = np.random.default_rng(7)
T0 = pd.Timestamp("2026-01-05", tz="UTC")        # an arbitrary synthetic clock

def make_genuine_tape(hours=12.0, rate=0.5, p0=4.0, seed=7):
    """A Poisson crowd: exp gaps, lognormal sizes, persistent flow, price impact."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rate, int(hours * 3600 * rate * 1.3))
    t = np.cumsum(gaps); t = t[t < hours * 3600]
    n = len(t)
    side = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    sticky = rng.random(n) < 0.35                  # flow persistence: buyers beget buyers
    for i in range(1, n):
        if sticky[i]: side[i] = side[i - 1]
    size = rng.lognormal(5.0, 1.3, n)              # heavy-tailed crowd of sizes
    dlogp = 2e-6 * side * np.sqrt(size) + rng.normal(0, 1.5e-4, n)
    price = p0 * np.exp(np.cumsum(dlogp))          # signed flow moves the price
    return pd.DataFrame({"t": t, "price": price, "size": size,
                         "side": side, "is_wash": False})

def inject_wash(tape, episodes, seed=11):
    """Splice in wash loops: fixed size, steady rhythm, alternating sides, no impact."""
    rng = np.random.default_rng(seed)
    blocks = [tape]
    for start_h, dur_min in episodes:
        t0, t1 = start_h * 3600.0, start_h * 3600.0 + dur_min * 60.0
        gap = rng.uniform(1.3, 1.9)                          # one robot, one rhythm
        times = np.arange(t0, t1, gap) + rng.normal(0, 0.05, len(np.arange(t0, t1, gap)))
        base = float(rng.choice([2000.0, 2500.0, 5000.0]))   # one notional, recycled
        sizes = base * (1 + rng.normal(0, 0.01, len(times)))
        sides = np.where(np.arange(len(times)) % 2 == 0, 1.0, -1.0)   # ping-pong
        px = np.interp(times, tape["t"], tape["price"])      # prevailing price, NO impact
        blocks.append(pd.DataFrame({"t": times, "price": px, "size": sizes,
                                    "side": sides, "is_wash": True}))
    out = pd.concat(blocks).sort_values("t").reset_index(drop=True)
    out["time"] = T0 + pd.to_timedelta(out["t"], unit="s")
    return out

WASH_EPISODES = [(5.0, 25), (7.5, 20), (9.2, 30), (11.0, 15)]   # (start hour, minutes)
tape = inject_wash(make_genuine_tape(), WASH_EPISODES)
share = tape.loc[tape.is_wash, "size"].sum() / tape["size"].sum() * 100
print(f"{len(tape):,} trades over 12 synthetic hours; "
      f"{int(tape.is_wash.sum()):,} are injected wash trades")
print(f"Wash share of total printed volume: {share:.1f}%")

# %%
vol_1m = tape.set_index("time").groupby([pd.Grouper(freq="1min"), "is_wash"])["size"] \
             .sum().unstack(fill_value=0.0)
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
axes[0].plot(tape["time"], tape["price"], color=PALETTE["ink"], linewidth=0.9)
for s_h, d_m in WASH_EPISODES:
    axes[0].axvspan(T0 + pd.Timedelta(hours=s_h), T0 + pd.Timedelta(hours=s_h, minutes=d_m),
                    color=PALETTE["red"], alpha=0.15)
panel(axes[0], "Price: the wash episodes (shaded) leave no trace on it")
axes[1].bar(vol_1m.index, vol_1m[False], width=1/1440, color=PALETTE["blue"], label="genuine")
axes[1].bar(vol_1m.index, vol_1m[True], width=1/1440, bottom=vol_1m[False],
            color=PALETTE["red"], label="injected wash")
axes[1].legend(); panel(axes[1], "One-minute volume: the same episodes dominate it")
axes[1].set_xlabel("Synthetic session time (UTC)")
gtitle(fig, "A wash-traded tape (synthetic data, illustrative)")
save(fig, "01_wash_tape.png"); plt.show()

# %% [markdown]
# **Volume that towers over everything around it while leaving no mark on price is the
# scheme's central contradiction.** The price wanders through the shaded wash windows
# exactly as it does everywhere else, because wash prints execute at the prevailing
# price and consume no real liquidity. Those same windows tower over their surroundings
# in the volume panel: a loud announcement that moves nothing. That gap is our first
# and strongest feature.
#
# ### 2a. Why genuine volume moves price but wash volume does not
#
# Genuine volume moves price because it carries information. Picture a well-dressed
# collector buying twenty stamps in a row. That signals to the market-maker that the
# collector may know something (an upcoming auction, a revaluation), so the ask rises
# to protect the spread. This is adverse selection: the *information content* of a
# trade is what makes the market-maker move the price. Kyle (1985) is the foundational
# model; the Amihud ratio is its applied descendant.
#
# Wash trades carry zero private information. The recycling party knows there is no
# signal, so the market-maker holds the ask steady. Price impact stays near zero no
# matter how large the volume.
#
# **Equation: the Amihud illiquidity ratio.** For a trade (or bucket of trades) $t$:
#
# $$\text{ILLIQ}_t = \frac{|r_t|}{V_t}$$
#
# where:
# - $|r_t|$ is the absolute log-return over the period (the price impact of the flow)
# - $V_t$ is the total traded volume over the same period
#
# A high value means a small volume moved the price a lot (illiquid, informed flow).
# A low value means a large volume moved the price barely at all, which is the
# wash-trading signature. We use $1/\text{ILLIQ}_t$ (flipped sign in the z-score)
# because we want volume relative to the impact it *should* have had.
#
# > **Key takeaway.** Algorithmic noise traders also have low impact-per-volume, so the
# > Amihud feature alone does not convict. The craft is combining it with the size,
# > timing and alternation signals below, none of which a noise trader exhibits.

# %% [markdown]
# ### 2b. Concept chart: volume vs price impact for genuine vs wash trades
#
# The chart below shows the Amihud mechanism directly: a scatter of absolute return
# against volume on synthetic data, with genuine trades in blue and wash trades in red.
# Genuine trades cluster along an upward-sloping cloud (more volume, more impact on
# average). Wash trades collapse onto the horizontal axis near zero impact, whatever
# their volume. The detector exploits exactly this gap.

# %%
# --- CONCEPT CHART: volume vs price impact (genuine vs wash) ------------------
# Build 5-min buckets of (volume, |return|) to illustrate the Amihud scatter.
bucket_g = tape[~tape.is_wash].set_index("time").groupby(pd.Grouper(freq="5min"))
bucket_w = tape[tape.is_wash].set_index("time").groupby(pd.Grouper(freq="5min"))

def _impact_vol(grp):
    vol = grp["size"].sum()
    ret = np.abs(np.log(grp["price"].iloc[-1] / grp["price"].iloc[0])) if len(grp) > 1 else 0.0
    return pd.Series({"vol": vol, "absret": ret})

iv_g = bucket_g.apply(_impact_vol).dropna()
iv_w = bucket_w.apply(_impact_vol).dropna()
iv_w = iv_w[iv_w["vol"] > 0]

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(iv_g["vol"], iv_g["absret"] * 1e4, alpha=0.45, s=18,
           color=PALETTE["blue"], label="Genuine buckets")
ax.scatter(iv_w["vol"], iv_w["absret"] * 1e4, alpha=0.65, s=22,
           color=PALETTE["red"], marker="x", label="Wash buckets")
ax.set_xlabel("Bucket volume (sum of trade sizes)")
ax.set_ylabel("|log-return| × 10⁴  (basis points)")
ax.legend()
titled(ax,
       "Volume vs price impact: genuine trades move price, wash trades do not",
       "5-min buckets, synthetic data. Each dot = one bucket. ILLIQ = y-axis / x-axis.")
save(fig, "01_impact_scatter.png"); plt.show()

# %% [markdown]
# Genuine buckets form a rising cloud: more volume, more price movement, because
# genuine flow carries information. Wash buckets (red crosses) collapse onto the
# horizontal axis regardless of volume. Their volume is large (designed to look busy)
# but their price impact is near zero, because no market-maker adjusts to a robot
# recycling inventory. The Amihud ratio (y-axis divided by x-axis) is high for genuine
# buckets and near zero for wash buckets, which is exactly the signal the detector will
# exploit.

# %% [markdown]
# **Now the fingerprints one at a time, before any scoring.** The chart below puts the
# size and timing signatures side by side, comparing a wash window against an ordinary
# window of the same length. The first-digit panel needs one sentence of background.

# %% [markdown]
# ### 2c. Benford's law: what honest size distributions look like
#
# A robot recycling one notional cannot match the distribution honest data produces.
# Every size in the wash episode shares a single first digit, collapsing the
# distribution onto one bar. Genuine trade sizes span several orders of magnitude and
# come from a scale-invariant process, so their first digits follow a predictable
# pattern. Cong, Li, Tang and Yang used exactly this family of authenticity tests to
# separate suspect exchanges from regulated ones. It is not an exotic tool; it is the
# first sanity check a serious analyst runs.
#
# Genuine data obeys this pattern because of logarithmic spacing. On a log number
# line, the interval from 1 to 2 is much wider (in relative terms) than the interval
# from 9 to 10, so scale-invariant processes spend more "time" in the low-digit region.
# Digit 1 leads about 30% of values; digit 9 appears under 5% of the time.
#
# **Equation: Benford's law.** For first significant digit $d \in \{1, 2, \ldots, 9\}$:
#
# $$P(d) = \log_{10}\!\left(1 + \frac{1}{d}\right)$$
#
# where:
# - $d$ is the first significant digit (1 through 9)
# - $P(d)$ is the probability of observing that digit as the first digit
#
# Two special cases worth memorising: $d = 1$ gives $\log_{10}(2) \approx 0.301$
# (digit 1 leads 30% of values); $d = 9$ gives $\log_{10}(10/9) \approx 0.046$
# (digit 9 is under 5%).
#
# **Applicability conditions.** Benford's law works well when:
# - the values span at least two to three orders of magnitude
# - they arise from a scale-invariant generative process (multiplication rather than
#   addition)
#
# BTC trade sizes on Binance span roughly three to four orders of magnitude and conform
# well. On a thin altcoin with a minimum lot size of 1 unit and a maximum of 1,000, the
# distribution is essentially uniform in log-space and Benford conformity would be
# spurious. Always check the range before applying this test.

# %%
# --- SYNTHETIC: size and timing fingerprints (illustrative) -------------------
def first_digit(x):
    x = np.asarray(x, float); x = x[x > 0]
    return np.floor(x / 10 ** np.floor(np.log10(x))).astype(int)

benford = np.log10(1 + 1 / np.arange(1, 10))
wash_win = tape[(tape.time >= T0 + pd.Timedelta(hours=9.2)) &
                (tape.time <= T0 + pd.Timedelta(hours=9.7))]
norm_win = tape[(tape.time >= T0 + pd.Timedelta(hours=2.0)) &
                (tape.time <= T0 + pd.Timedelta(hours=2.5))]

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
bins = np.logspace(np.log10(tape["size"].min()), np.log10(tape["size"].max()), 50)
axes[0].hist(tape.loc[~tape.is_wash, "size"], bins=bins, color=PALETTE["blue"],
             alpha=0.8, label="genuine")
axes[0].hist(tape.loc[tape.is_wash, "size"], bins=bins, color=PALETTE["red"],
             alpha=0.8, label="wash")
axes[0].set_xscale("log"); axes[0].legend()
panel(axes[0], "Sizes: a crowd vs one notional"); axes[0].set_xlabel("Trade size")

for win, lbl, c in [(norm_win, "ordinary 30 min", PALETTE["blue"]),
                    (wash_win, "wash 30 min", PALETTE["red"])]:
    gaps = win["t"].diff().dropna()
    axes[1].hist(gaps, bins=np.arange(0, 8, 0.25), density=True, alpha=0.65,
                 color=c, label=lbl)
axes[1].legend(); panel(axes[1], "Arrival gaps: crowd vs metronome")
axes[1].set_xlabel("Seconds between trades")

digs = np.arange(1, 10)
obs_g = np.bincount(first_digit(tape.loc[~tape.is_wash, "size"]), minlength=10)[1:]
obs_w = np.bincount(first_digit(wash_win["size"]), minlength=10)[1:]
axes[2].bar(digs - 0.2, obs_g / obs_g.sum(), width=0.4, color=PALETTE["blue"], label="genuine")
axes[2].bar(digs + 0.2, obs_w / obs_w.sum(), width=0.4, color=PALETTE["red"], label="wash window")
axes[2].plot(digs, benford, "o-", color=PALETTE["ink"], linewidth=1.2,
             markersize=4, label="Benford's law")
axes[2].legend(); panel(axes[2], "First digit of trade size")
axes[2].set_xlabel("First significant digit")
gtitle(fig, "Three wash fingerprints, isolated (synthetic data, illustrative)")
save(fig, "01_wash_fingerprints.png"); plt.show()

# %% [markdown]
# **Here is what you should see.** Genuine sizes spread across three orders of
# magnitude; the wash sizes are a single red spike. Genuine arrival gaps decay
# exponentially, the textbook Poisson signature, while the wash window piles up at the
# robot's chosen rhythm. And the genuine tape's first digits track Benford's curve
# closely, while the wash window's first digits collapse onto the loop's one leading
# digit. None of these alone is damning (real traders also like round sizes, and a busy
# news minute is also regular-ish); the craft is combining them.

# %% [markdown]
# ### 2d. The five features and the composite wash score
#
# We aggregate the tape into five-minute buckets and compute five features per bucket.
# Here is what each feature measures and why its sign points the way it does.
#
# **Feature 1 -- Volume.** Wash episodes print high volume. Sign: positive (high is
# suspicious).
#
# **Feature 2 -- Amihud price impact.** The ratio $\text{ILLIQ}_t = |r_t| / V_t$.
# Wash volume has low impact-per-volume. Sign: negative (low is suspicious; the score
# subtracts this z-score, so a low ILLIQ drives the score up).
#
# **Feature 3 -- Modal-size share.** The fraction of trades in the bucket whose size
# rounds (to 2 significant figures) to the most common value. A robot recycling one
# notional scores near 1; a human crowd scores near 0. Sign: positive.
#
# **Feature 4 -- Side alternation.** The fraction of consecutive trade pairs where the
# side (buy/sell) flips. The ping-pong loop alternates perfectly; honest flow is
# *persistent* (buyers beget buyers), so genuine alternation sits well below 0.5. Sign:
# positive.
#
# **Feature 5 -- Gap CV (coefficient of variation of inter-arrival gaps).** A Poisson
# crowd has CV near 1; a robot on a fixed rhythm has CV near 0. Sign: negative (low is
# suspicious; the score subtracts this z-score).
#
# **Equation: the composite wash score.** For bucket $t$, having standardised each
# feature to a robust z-score $z_{\cdot}$:
#
# $$\text{WashScore}_t = \frac{z_{\text{vol}} - z_{\text{impact}} + z_{\text{modal}}
#   + z_{\text{altern}} - z_{\text{gapCV}}}{5}$$
#
# where:
# - $z_{\text{vol}}$: robust z of bucket volume (high volume raises the score)
# - $z_{\text{impact}}$: robust z of Amihud ratio (low impact raises the score, hence the minus)
# - $z_{\text{modal}}$: robust z of modal-size share (high share raises the score)
# - $z_{\text{altern}}$: robust z of alternation rate (high alternation raises the score)
# - $z_{\text{gapCV}}$: robust z of gap CV (low CV raises the score, hence the minus)
#
# Each $z$ is clipped to $[-5, 5]$ before averaging, so one extreme bucket cannot dominate.
#
# **Equation: the robust z-score.** For a series $x_t$ against a trailing window of
# prior observations:
#
# $$z_t = \frac{x_t - \widetilde{x}_{t-1}}{1.4826 \times \widetilde{\text{MAD}}_{t-1}}$$
#
# where:
# - $\widetilde{x}_{t-1}$ is the median of the prior window (shifted by one step so no
#   information from $t$ leaks in)
# - $\widetilde{\text{MAD}}_{t-1}$ is the median absolute deviation of the same window
# - $1.4826$ is a consistency factor that makes $1.4826 \times \text{MAD}$ equal to
#   $\sigma$ when the data are normally distributed; it keeps the z-score interpretable
#   without assuming normality
#
# We use median and MAD rather than mean and standard deviation so one extreme bucket
# cannot drag the yardstick: a five-standard-deviation news burst does not permanently
# inflate what counts as "high volume" for the rest of the session.
#
# > **Note on equal weighting.** Dividing by 5 gives each feature equal weight. In
# > this synthetic data, z_volume and z_modal_share are the two strongest separators;
# > z_impact is the weakest individual feature because the AR(1) price model already
# > limits impact variability within any 5-minute bucket (as you will see in the
# > printed table). In practice the relative strengths depend on the injection style.
# > Equal weighting is transparent and robust when all features share a comparable
# > z-score scale. Unequal weights fitted to historical data can improve precision but
# > risk overfitting to the injection style. Part 2 explores this trade-off explicitly.

# %%
# --- The detector: bucket features + robust trailing z-scores -----------------
def tape_features(df, freq="5min"):
    """Per-bucket wash features from a tape with columns time/price/size/side."""
    g = df.set_index("time").groupby(pd.Grouper(freq=freq))
    vol = g["size"].sum()
    last = g["price"].last().ffill()
    absret = np.log(last).diff().abs()
    feats = pd.DataFrame({
        "volume": vol,
        "n_trades": g["size"].count(),
        "impact": absret / vol.replace(0, np.nan),            # Amihud: |return| per volume
        "modal_share": g["size"].apply(
            lambda s: (np.round(s / 10 ** np.floor(np.log10(s)), 1).value_counts().iloc[0]
                       / len(s)) if len(s) >= 5 else np.nan),
        "alternation": g["side"].apply(
            lambda s: (np.diff(s) != 0).mean() if len(s) >= 5 else np.nan),
        "gap_cv": g.apply(lambda x: (np.diff(x.index.asi8).std()
                                     / np.diff(x.index.asi8).mean())
                          if len(x) >= 5 else np.nan),
    })
    return feats[feats["n_trades"] > 0]

def trailing_z(s, win, minp):
    """Robust z vs a STRICTLY PRIOR window: median/MAD, shifted one step.

    Formula: z_t = (x_t - median(prior window)) / (1.4826 * MAD(prior window))
    The .shift(1) ensures no information from bucket t leaks into its own yardstick.
    """
    med = s.rolling(win, min_periods=minp).median().shift(1)
    mad = s.rolling(win, min_periods=minp).apply(
        lambda x: np.median(np.abs(x - np.median(x))), raw=True).shift(1)
    return ((s - med) / (1.4826 * mad.replace(0, np.nan))).clip(-8, 8)

def wash_score(feats, win, minp):
    """Composite wash score: signed average of five robust z-scores.

    WashScore = (z_vol - z_impact + z_modal + z_altern - z_gapCV) / 5
    Positive signs: volume, modal share, alternation (high = wash-like).
    Negative signs: impact, gap CV (low = wash-like, so we subtract their z-scores).
    """
    z = pd.DataFrame({
        "z_volume": trailing_z(feats["volume"], win, minp),
        "z_impact": trailing_z(feats["impact"], win, minp),
        "z_modal": trailing_z(feats["modal_share"], win, minp),
        "z_altern": trailing_z(feats["alternation"], win, minp),
        "z_gapcv": trailing_z(feats["gap_cv"], win, minp),
    })
    z["score"] = (z["z_volume"].clip(-5, 5) - z["z_impact"].clip(-5, 5)
                  + z["z_modal"].clip(-5, 5) + z["z_altern"].clip(-5, 5)
                  - z["z_gapcv"].clip(-5, 5)) / 5
    return z

F = tape_features(tape)
Z = wash_score(F, win=36, minp=24)                 # yardstick: the prior 2-3 hours
truth = (tape.set_index("time").groupby(pd.Grouper(freq="5min"))
         .apply(lambda x: x.loc[x.is_wash, "size"].sum() / max(x["size"].sum(), 1e-9))
         .reindex(F.index) > 0.20)                 # bucket is "wash" if >20% of volume is
print(Z[["z_volume", "z_impact", "z_modal", "z_altern", "z_gapcv"]]
      .groupby(truth).mean().round(2).rename(index={False: "clean buckets",
                                                    True: "wash buckets"}))

# %%
zcols = ["z_volume", "z_impact", "z_modal", "z_altern", "z_gapcv"]
names = ["Volume (expect HIGH)", "Impact per volume (expect LOW)",
         "Modal-size share (expect HIGH)", "Side alternation (expect HIGH)",
         "Arrival-gap CV (expect LOW)"]
fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True, layout="constrained")
for ax, col, name in zip(axes, zcols, names):
    ax.plot(Z.index, Z[col], color=PALETTE["ink"], linewidth=1.0)
    ax.axhline(0, color=PALETTE["grey"], linestyle="--", linewidth=0.8)
    for s_h, d_m in WASH_EPISODES:
        ax.axvspan(T0 + pd.Timedelta(hours=s_h), T0 + pd.Timedelta(hours=s_h, minutes=d_m),
                   color=PALETTE["red"], alpha=0.15)
    panel(ax, name)
axes[-1].set_xlabel("Synthetic session time (UTC), shaded = injected wash")
gtitle(fig, "Five features, robust trailing z-scores (synthetic data, illustrative)")
save(fig, "01_wash_features.png"); plt.show()

# %%
THRESH = 1.5
alerts = Z["score"] > THRESH
tp = int((alerts & truth).sum()); fp = int((alerts & ~truth).sum())
fn = int((~alerts & truth).sum())
prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)

fig, ax = plt.subplots()
ax.plot(Z.index, Z["score"], color=PALETTE["ink"], linewidth=1.2)
ax.axhline(THRESH, color=PALETTE["red"], linestyle="--", linewidth=1.2,
           label=f"alert threshold = {THRESH}")
for s_h, d_m in WASH_EPISODES:
    ax.axvspan(T0 + pd.Timedelta(hours=s_h), T0 + pd.Timedelta(hours=s_h, minutes=d_m),
               color=PALETTE["red"], alpha=0.15)
ax.scatter(Z.index[alerts], Z["score"][alerts], color=PALETTE["red"], s=22, zorder=3)
titled(ax, "The composite wash score against the injected truth",
       "Shaded spans = injected wash episodes. Dots = buckets the detector flags.")
ax.set_ylabel("Wash score (mean of five signed z-scores)"); ax.legend()
save(fig, "01_wash_score.png"); plt.show()

print(f"Buckets flagged: {int(alerts.sum())} of {len(Z)} "
      f"(true wash buckets: {int(truth.sum())})")
print(f"Precision {prec:.2f}   Recall {rec:.2f}   at threshold {THRESH}")

# %% [markdown]
# **All five panels respond the predicted way inside the shaded windows.** Volume,
# modal share and alternation spike upward; impact and gap CV collapse downward. The
# per-group means printed above the chart quantify the separation. The composite score
# then stands clear of the noise in all four episodes, and the printed precision and
# recall on ground-truth labels are the first properly scored detection result in this
# repo.
#
# > **Important qualification.** Precision 1.00 and recall 1.00 on synthetic data
# > reflect that the injected wash is deliberately blatant: a fixed notional printed on
# > a metronome with perfect ping-pong alternation. On subtler or real abuse these
# > figures would collapse, the same way a smoke alarm calibrated in a burning bin has
# > no idea how it will perform in a smouldering wiring fault. We have the luxury of
# > knowing ground truth *only* because we injected the abuse ourselves. Part 2 grades
# > injection intensity from blatant down to near-invisible and measures exactly how
# > precision and recall fall as the signal fades.
#
# > **What to look for.** On five-minute buckets against a trailing robust yardstick:
# > - **Volume z above +2 with impact z below 0 at the same time** is the core wash
# >   pattern (genuine news bursts send *both* up).
# > - **Modal-size share above roughly 0.3** of trades at one rounded size is
# >   machine-like (genuine tapes usually sit well below that, though round-size-loving
# >   humans push it up).
# > - **Alternation persistently above about 0.6** fights the well-documented
# >   persistence of genuine order flow.
# > - **Gap CV well below 1** says arrivals are more regular than a Poisson crowd,
# >   which honest crowds essentially never are.
# >
# > One fingerprint is a coincidence; three or more together, sustained across
# > consecutive buckets, is a case file.
#
# > **Key takeaway.** Wash trading is volume that does no work. Score activity against
# > the impact it should have had, and the theatre separates from the trade.

# %% [markdown]
# ## 3. The same screens on the real Binance tape
#
# Now the identical pipeline, byte for byte the same feature code, on the real public
# trade tape. We pull the most recent aggregate trades for two symbols: **BTCUSDT**,
# the deepest and most scrutinised market in crypto, and **DOGEUSDT**, a major
# meme-coin pair, liquid but with a noisier retail crowd. An *aggregate* trade groups
# the fills of one taker order at one price, so each row is one aggression event, which
# is exactly the granularity our features want.
#
# Binance spot majors are surveilled by the venue and watched by researchers, so we
# expect both tapes to read clean. The value of the exercise is calibration: what do
# the five features look like when, as far as anyone can tell, the tape is honest?
#
# **The Binance side convention.** In the Binance aggTrades schema, `buyer_is_maker`
# indicates whether the buyer was the passive (resting) party. When `buyer_is_maker =
# True`, the aggressor was a seller crossing the book, so the taker flow is negative
# (sell aggression). When `buyer_is_maker = False`, the aggressor was a buyer crossing
# the book, so the taker flow is positive (buy aggression). In code:
# `side = +1` if `buyer_is_maker = False` (taker buy), `side = -1` if
# `buyer_is_maker = True` (taker sell). The alternation feature counts how often
# consecutive taker aggressions flip sign, so misreading this convention would flip the
# interpretation of the persistence signal.

# %%
# --- REAL DATA: the public tape for a major and a meme major ------------------
real = {sym: get_agg_trades(sym, n_trades=60_000) for sym in ["BTCUSDT", "DOGEUSDT"]}
for sym, df in real.items():
    span = (df["time"].iloc[-1] - df["time"].iloc[0]).total_seconds() / 3600
    print(f"{sym}: {len(df):,} aggregate trades covering {span:.1f} hours "
          f"({df['time'].iloc[0]:%Y-%m-%d %H:%M} -> {df['time'].iloc[-1]:%H:%M} UTC)")

def to_tape(df):
    """Map Binance aggTrades to the tape schema.

    Side convention: buyer_is_maker=False means the aggressor was a buyer (taker buy),
    so side = +1. buyer_is_maker=True means a passive buyer rested; the aggressor was
    a seller (taker sell), so side = -1. The alternation feature counts sign flips in
    consecutive taker aggressions.
    """
    return pd.DataFrame({"time": df["time"], "price": df["price"], "size": df["qty"],
                         "side": np.where(df["buyer_is_maker"], -1.0, 1.0)})

fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
for ax, (sym, df) in zip(axes, real.items()):
    t = to_tape(df)
    ax.plot(t["time"], t["price"], color=PALETTE["blue"], linewidth=0.9)
    panel(ax, f"{sym}: last {len(t):,} aggregate trades")
axes[-1].set_xlabel("UTC time")
gtitle(fig, "The real tape (Binance public aggTrades, keyless)")
save(fig, "01_real_tape.png"); plt.show()

# %%
# Same feature code, one-minute buckets, yardstick = the prior hour of buckets.
RF, RZ = {}, {}
for sym, df in real.items():
    RF[sym] = tape_features(to_tape(df), freq="1min")
    RZ[sym] = wash_score(RF[sym], win=60, minp=30)

fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for j, (sym, c) in enumerate([("BTCUSDT", PALETTE["blue"]), ("DOGEUSDT", PALETTE["amber"])]):
    axes[0, j].hist(RF[sym]["alternation"].dropna(), bins=30, color=c, alpha=0.85)
    axes[0, j].axvline(0.6, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    panel(axes[0, j], f"{sym}: side alternation")
    axes[0, j].set_xlabel("Per-minute alternation rate")
    axes[1, j].hist(RF[sym]["modal_share"].dropna(), bins=30, color=c, alpha=0.85)
    axes[1, j].axvline(0.3, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    panel(axes[1, j], f"{sym}: modal-size share")
    axes[1, j].set_xlabel("Share of trades at the modal size")
gtitle(fig, "Where the real tape sits against the wash thresholds (red dashed)")
save(fig, "01_real_wash_features.png"); plt.show()

# %%
# Benford on the real tape: do trade sizes conform like honest data should?
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, (sym, df) in zip(axes, real.items()):
    obs = np.bincount(first_digit(df["qty"]), minlength=10)[1:]
    ax.bar(digs, obs / obs.sum(), width=0.6, color=PALETTE["teal"], label="observed")
    ax.plot(digs, benford, "o-", color=PALETTE["ink"], linewidth=1.2, markersize=4,
            label="Benford's law")
    panel(ax, f"{sym}: first digit of trade size")
    ax.set_xlabel("First significant digit"); ax.legend()
gtitle(fig, "Benford's law on the real tape (Binance public aggTrades)")
save(fig, "01_real_benford.png"); plt.show()

for sym, df in real.items():
    obs = np.bincount(first_digit(df["qty"]), minlength=10)[1:]
    p = obs / obs.sum()
    mad_dev = np.abs(p - benford).mean()
    print(f"{sym}: mean absolute deviation from Benford = {mad_dev:.4f} "
          f"(digit-1 share {p[0]:.2f} vs Benford {benford[0]:.2f})")

# %%
# The composite score on the real tape: rank the most suspicious minutes.
for sym in real:
    top = RZ[sym].dropna(subset=["score"]).nlargest(3, "score")
    print(f"\n{sym}: top three minutes by wash score (screening leads, NOT findings)")
    print(top[["score", "z_volume", "z_impact", "z_modal", "z_altern"]].round(2).to_string())

# %% [markdown]
# **Policed majors read clean.** The alternation histograms sit comfortably below the
# 0.6 line (real flow is persistent), modal-size shares mostly sit below 0.3, and first
# digits hug Benford's curve, which is the statistical face of an honest crowd. Notice
# also *which way* each tape deviates where it does: a visible bump of round sizes
# (digit 1, and mantissas like 1.0) is human round-number preference, not a robot, and
# it is exactly why no single fingerprint convicts.
#
# The ranked minutes printed above are how a surveillance system would consume these
# features: not as verdicts but as a queue. On a policed major the queue's top entries
# are typically news bursts (volume AND impact high together; look at the sign of
# `z_impact`) rather than the volume-without-impact signature.
#
# The literature's consistent finding is that the wash problem lives mostly *off*
# venues like this one: on unregulated exchanges courting ranking sites, in thin alt
# pairs around listing events, and in NFT markets where a single wallet pair can paint
# a floor price. The screens you just built are the cheap first pass a listings or
# index team would run before trusting any venue's printed volume. The academic
# versions of them (Benford conformity, size clustering, tail decay, volume-impact
# coherence) reshaped which exchanges price indices dare to use.
#
# > **Key takeaway.** Calibrate on a policed tape so you know what honest looks like.
# > The screens earn their keep the day you point them at a venue that fails them.

# %% [markdown]
# ## 4. Spoofing and layering: intent that vanishes when tested
#
# A spoofer places a large limit order he never intends to fill: the invented rival
# buyer. You raise your bid; the rival evaporates. The lie worked because displayed
# demand changed your behaviour *without ever having to be real*, and it was safe
# because you could not call the rival's bluff before deciding. Now give the lie a
# public stage. A limit order book displays everyone's resting bids and offers, so a
# manipulator can place a large, visible order (the fake rival), wait for others to
# react, trade the *other* side at the price they pushed to, and cancel the fake. That
# is **spoofing**. **Layering** is the same trick built from several orders stacked at
# successive price levels to look like a wall of demand. Both are explicitly criminal
# in US law (the Dodd-Frank Act, 2010, s. 747, amending CEA s. 4c(a)(5); the Coscia
# and Sarao cases in the further reading) and sit squarely inside the EU's MAR and,
# for crypto-assets, MiCA's market-abuse title.
#
# **What the fingerprints must capture.** Public endpoints give us book snapshots, not
# message-by-message data, so the canonical order-to-trade ratio is out of reach. What
# we watch instead is the three observable moments of the scheme:
# - the *appearance* of implausibly large displayed size on one side
# - the *pressure* while it stands (the book is suddenly lopsided, and price tends to
#   drift away from the wall)
# - the *evaporation*, cancellation without execution, usually right after the
#   spoofer's genuine order on the other side fills

# %% [markdown]
# ### 4a. Anatomy of a healthy limit order book
#
# A healthy book is thin at the touch and thicker further back, because patient traders
# accumulate at worse prices. The innermost prices are the *bid* (best buyer) and *ask*
# (best seller); the gap between them is the *spread*, and those two prices together
# are the *touch*. Moving away from the touch, each successive level is worse for the
# participant but tends to hold more resting size. The result is a roughly pyramidal
# depth profile.
#
# **The three spoof features in this geometry:**
#
# 1. **Depth imbalance** -- the ratio of total bid depth to total ask depth.
#    Formally, for total bid depth $B$ and total ask depth $A$:
#
#    $$\text{Imbalance} = \frac{B - A}{B + A}$$
#
#    where:
#    - $B$ is the sum of all displayed bid sizes across observed levels
#    - $A$ is the sum of all displayed ask sizes across observed levels
#    - The ratio lies in $[-1, 1]$; zero means perfectly balanced
#
#    A spoof wall on the bid side forces this toward $+1$.
#
# 2. **Wall ratio** -- how large is the biggest single level relative to its recent norm:
#
#    $$\text{WallRatio}_t = \frac{\max_i \text{(level size)}_t}{\text{rolling median of prior max sizes}}$$
#
#    where the rolling median uses a strictly prior window (the same decision-time rule
#    as the wash detector). A spoof is, by design, an outsize level; in a balanced
#    healthy book the wall ratio rarely strays far above 1.
#
# 3. **Evaporation without execution** -- size that disappears between snapshots at a
#    price the market never traded through. Genuine orders die by execution (price
#    reaches them); spoofed orders die by cancellation before that happens.
#
# The chart below draws the pre-spoof structure of the synthetic book so you can see
# the healthy baseline before any manipulation is injected.

# %%
# --- CONCEPT CHART: healthy order book anatomy (synthetic, pre-spoof) ---------
# Build a representative single-snapshot anatomy chart from a small helper.
rng_ob = np.random.default_rng(42)
levels_demo = 10
lvl_mult_demo = 1 + 0.25 * np.arange(levels_demo)
bid_demo = rng_ob.lognormal(3.6, 0.5, levels_demo) * lvl_mult_demo
ask_demo = rng_ob.lognormal(3.6, 0.5, levels_demo) * lvl_mult_demo
mid_demo = 100.0
spread_demo = 0.10
bid_px_demo = mid_demo - spread_demo / 2 - np.arange(levels_demo) * 0.05
ask_px_demo = mid_demo + spread_demo / 2 + np.arange(levels_demo) * 0.05

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

# Left panel: depth profile (pyramid shape)
axes[0].barh(np.arange(levels_demo), bid_demo, color=PALETTE["green"], alpha=0.75,
             label="Bid levels (distance from touch →)")
axes[0].barh(-np.arange(levels_demo), ask_demo, color=PALETTE["red"], alpha=0.75,
             label="Ask levels (distance from touch →)")
axes[0].axhline(0, color=PALETTE["ink"], linewidth=1.2, linestyle="--")
axes[0].set_yticks(list(range(-levels_demo + 1, levels_demo)))
axes[0].set_yticklabels([f"Ask L{abs(i)}" if i < 0 else ("Touch" if i == 0 else f"Bid L{i}")
                          for i in range(-levels_demo + 1, levels_demo)], fontsize=8)
axes[0].set_xlabel("Displayed size (arbitrary units)")
axes[0].legend(fontsize=8)
panel(axes[0], "Depth profile: the healthy pyramid")

# Right panel: price ladder
bid_colours = [PALETTE["green"]] * levels_demo
ask_colours = [PALETTE["red"]] * levels_demo
axes[1].barh(bid_px_demo, bid_demo / bid_demo.max(), color=PALETTE["green"], alpha=0.7,
             height=0.03, label="Bid resting size")
axes[1].barh(ask_px_demo, ask_demo / ask_demo.max(), color=PALETTE["red"], alpha=0.7,
             height=0.03, label="Ask resting size")
axes[1].axhspan(bid_px_demo[0], ask_px_demo[0], color=PALETTE["amber"], alpha=0.18,
                label=f"Spread ({spread_demo:.2f})")
axes[1].set_xlabel("Relative displayed size (normalised)")
axes[1].set_ylabel("Price level (USDT)")
axes[1].legend(fontsize=8)
panel(axes[1], "Price ladder: touch, spread, and depth")

gtitle(fig, "Anatomy of a healthy limit order book (synthetic, illustrative)")
save(fig, "01_book_anatomy.png"); plt.show()

# %% [markdown]
# The healthy pyramid narrows at the touch and widens below it. A spoof inserts one
# bar ten times taller than its neighbours, two to four steps from the touch. The
# imbalance and wall-ratio features detect this without human eyes.
#
# **Market-making vs spoofing.** Legitimate market-makers also hold large resting
# orders and cancel them frequently. They differ from spoofers in three ways. First,
# they hold orders on *both* sides at once, so the book does not become sharply
# lopsided. Second, their cancellations track the mid price (they are adjusting quotes,
# not fleeing a fill). Third, their order-to-trade ratio, while high, is stable and
# consistent across the session rather than episodic. Real surveillance systems layer
# these behavioural flags in alongside the static book features to tell the two
# profiles apart. Our snapshot-based detector cannot see intra-snapshot cancellations
# and will occasionally flag a market-maker's inventory adjustment; that is a known
# limitation, stated in Section 5.

# %% [markdown]
# ### 4b. Synthetic spoofed book and detector

# %%
# --- SYNTHETIC: an order book with spoof episodes injected (illustrative) -----
def make_book(n_snap=1800, levels=10, n_spoofs=5, seed=21):
    rng = np.random.default_rng(seed)
    lvl_mult = 1 + 0.25 * np.arange(levels)              # deeper levels rest larger
    bid = np.zeros((n_snap, levels)); ask = np.zeros((n_snap, levels))
    bid[0] = rng.lognormal(3.6, 0.5, levels) * lvl_mult
    ask[0] = rng.lognormal(3.6, 0.5, levels) * lvl_mult
    mid = np.empty(n_snap); mid[0] = 100.0
    # spoof schedule: (start, duration, side) with +1 = bid-side wall (pushes price UP)
    starts = rng.choice(np.arange(400, n_snap - 60), n_spoofs, replace=False)
    spoofs = [(int(s), int(rng.integers(15, 40)), int(rng.choice([-1, 1])))
              for s in np.sort(starts)]
    flag = np.zeros(n_snap, int)
    for s, d, sd in spoofs:
        flag[s:s + d] = sd
    wall_mult = {(s, d, sd): rng.uniform(6, 12) for (s, d, sd) in spoofs}
    for t in range(1, n_snap):
        bid[t] = 0.92 * bid[t-1] + 0.08 * rng.lognormal(3.6, 0.5, levels) * lvl_mult
        ask[t] = 0.92 * ask[t-1] + 0.08 * rng.lognormal(3.6, 0.5, levels) * lvl_mult
        drift = 0.0
        for (s, d, sd) in spoofs:
            if s <= t < s + d:
                wall = wall_mult[(s, d, sd)] * np.exp(3.6) * np.array([0.5, 0.3, 0.2])
                if sd > 0: bid[t, 2:5] += wall * 3
                else:      ask[t, 2:5] += wall * 3
                drift = 0.004 * sd                       # price pressured away from the wall
        mid[t] = mid[t-1] + drift + rng.normal(0, 0.008)
    cols = {f"bid_sz_{i}": bid[:, i] for i in range(levels)}
    cols.update({f"ask_sz_{i}": ask[:, i] for i in range(levels)})
    book = pd.DataFrame(cols)
    book["mid"] = mid; book["spoof"] = flag
    return book, spoofs

book, spoofs = make_book()
print(f"{len(book):,} one-second snapshots, {len(spoofs)} injected spoof episodes:")
for s, d, sd in spoofs:
    print(f"  t = {s:4d}s for {d:2d}s on the {'BID (push up)' if sd > 0 else 'ASK (push down)'} side")

# %%
bid_cols = [c for c in book if c.startswith("bid_sz")]
ask_cols = [c for c in book if c.startswith("ask_sz")]
heat = np.log1p(np.vstack([book[ask_cols].values[:, ::-1].T, book[bid_cols].values.T]))

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained",
                         gridspec_kw={"height_ratios": [1, 2]})
axes[0].plot(book.index, book["mid"], color=PALETTE["ink"], linewidth=1.0)
for s, d, sd in spoofs:
    axes[0].axvspan(s, s + d, color=PALETTE["red"] if sd < 0 else PALETTE["green"], alpha=0.18)
panel(axes[0], "Mid price (green span = bid-side spoof, red = ask-side)")
im = axes[1].imshow(heat, aspect="auto", origin="upper", cmap="Blues",
                    extent=[0, len(book), -10, 10])
axes[1].axhline(0, color=PALETTE["ink"], linewidth=0.8)
axes[1].set_ylabel("Ask levels  |  Bid levels")
panel(axes[1], "Displayed size by level (bright = large): the walls are visible")
axes[1].set_xlabel("Snapshot (seconds)")
fig.colorbar(im, ax=axes[1], shrink=0.8, label="log(1 + size)")
gtitle(fig, "A spoofed order book (synthetic data, illustrative)")
save(fig, "01_spoof_book.png"); plt.show()

# %% [markdown]
# Each spoof episode is a short bright streak a few levels from the touch:
# implausible size, briefly present, then gone. The price leans away from each wall
# while it stands and stops leaning the moment the wall evaporates. The streaks are
# obvious here because we built them to be; the detector's job is to find them without
# eyes, from features a computer can watch at scale.

# %% [markdown]
# ### 4c. Spoof detector: equations and implementation
#
# The detector computes two standardised features per snapshot.
#
# **Feature 1 -- Depth imbalance z-score.** The raw imbalance is:
#
# $$\text{Imbalance}_t = \frac{B_t - A_t}{B_t + A_t}$$
#
# This is then standardised with the same robust trailing z-score formula used for wash
# detection:
#
# $$z_{\text{imb},t} = \frac{\text{Imbalance}_t - \widetilde{\text{Imbalance}}_{t-1}}
#   {1.4826 \times \widetilde{\text{MAD}}_{t-1}}$$
#
# A spoof wall on the bid side drives $B_t$ upward, pushing $z_{\text{imb},t}$ strongly
# positive. A spoof on the ask side does the reverse.
#
# **Feature 2 -- Wall ratio.** The ratio of the largest single displayed level to its
# recent rolling median (strictly prior window):
#
# $$\text{WallRatio}_t = \frac{\max_i \text{level}_i(t)}{\text{rolling median}_{t-1}(\max_i \text{level}_i)}$$
#
# A value well above 1 (say, above 5) signals a level far outside its recent norm.
#
# **Composite spoof score.** The two features are averaged after clipping:
#
# $$\text{SpoofScore}_t = \frac{|z_{\text{imb},t}|_{\,\text{clip}\,[0,5]}
#   + (\text{WallRatio}_t - 1)_{\,\text{clip}\,[0,5]}}{2}$$
#
# We use the absolute value of $z_{\text{imb}}$ because spoof walls can appear on
# either side; a perfectly balanced book after the wall is removed is not suspicious.

# %%
# --- The spoof detector: imbalance z, wall ratio, evaporation events ----------
def spoof_features(book, win, minp):
    """Compute depth imbalance z, wall ratio, and evaporation markers per snapshot.

    Imbalance = (bid_depth - ask_depth) / (bid_depth + ask_depth)
    WallRatio = max level size / rolling_median(max level size, prior window)
    Evaporation: side depth drops >30% in one snapshot (approximation at 1s resolution).
    """
    bd, ad = book[bid_cols].sum(axis=1), book[ask_cols].sum(axis=1)
    imb = (bd - ad) / (bd + ad)
    z_imb = trailing_z(imb, win, minp)
    biggest = book[bid_cols + ask_cols].max(axis=1)
    wall_ratio = biggest / biggest.rolling(win, min_periods=minp).median().shift(1)
    evap_bid = (bd.diff() < -0.30 * bd.shift(1))         # a third of the side, gone in 1s
    evap_ask = (ad.diff() < -0.30 * ad.shift(1))
    return pd.DataFrame({"imbalance": imb, "z_imb": z_imb, "wall_ratio": wall_ratio,
                         "evap": evap_bid | evap_ask, "bid_depth": bd, "ask_depth": ad})

SF = spoof_features(book, win=180, minp=90)
SF["score"] = (SF["z_imb"].abs().clip(0, 5) + (SF["wall_ratio"] - 1).clip(0, 5)) / 2
struth = book["spoof"] != 0

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
axes[0].plot(SF.index, SF["z_imb"], color=PALETTE["ink"], linewidth=0.9)
for lvl in (2.5, -2.5):
    axes[0].axhline(lvl, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[0], "Depth-imbalance z (the lean)")
axes[1].plot(SF.index, SF["wall_ratio"], color=PALETTE["ink"], linewidth=0.9)
axes[1].axhline(5, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[1], "Wall ratio: largest level vs its recent norm")
axes[2].plot(SF.index, SF["score"], color=PALETTE["ink"], linewidth=0.9)
axes[2].axhline(1.5, color=PALETTE["red"], linestyle="--", linewidth=1.2)
evap_t = SF.index[SF["evap"]]
axes[2].scatter(evap_t, np.full(len(evap_t), -0.3), marker="^", s=30,
                color=PALETTE["amber"], label="evaporation event")
panel(axes[2], "Composite spoof score, evaporations marked")
axes[2].legend(loc="upper left")
for ax in axes:
    for s, d, sd in spoofs:
        ax.axvspan(s, s + d, color=PALETTE["red"] if sd < 0 else PALETTE["green"], alpha=0.15)
axes[2].set_xlabel("Snapshot (seconds), shaded = injected spoof")
gtitle(fig, "Spoof features against the injected truth (synthetic data, illustrative)")
save(fig, "01_spoof_features.png"); plt.show()

salerts = SF["score"] > 1.5
stp = int((salerts & struth).sum()); sfp = int((salerts & ~struth).sum())
sfn = int((~salerts & struth).sum())
sprec = stp / max(stp + sfp, 1)
srec  = stp / max(stp + sfn, 1)
print(f"Snapshot-level precision {sprec:.2f}, "
      f"recall {srec:.2f} at score > 1.5")

# Count evaporation events within a few snapshots after each episode ends.
# Note: the AR(1) book model blends depth levels smoothly across snapshots, so total
# bid/ask depth never drops sharply enough to fire the 30%-drop threshold even at
# episode end -- the wall is removed gradually as the AR(1) mean-reverts. The
# evaporation marker is therefore expected to show 0 of 5 here. On a real book (or a
# step-function cancellation model) the drop would be instantaneous and the marker
# would fire. This is noted honestly below.
n_evap_after = sum(int(SF["evap"].iloc[s + d: s + d + 5].any()) for s, d, sd in spoofs)
print(f"Evaporation events within 5s of an episode ending: {n_evap_after} of {len(spoofs)}")

# %% [markdown]
# While each wall stands, imbalance z pins to one side and wall ratio spikes well
# above its everyday range. These two are the core signal for this detector. The
# evaporation count (printed above) will read 0 of 5, and that is correct: the AR(1)
# book model used in the simulation blends depth levels smoothly across snapshots, so
# even when a spoof episode ends, the total bid or ask depth mean-reverts gradually
# rather than collapsing in one step. The 30%-drop threshold therefore never fires. On
# a real order book (or a simulation where cancellations are instantaneous), the depth
# would drop to zero in a single snapshot and the evaporation marker would fire
# reliably. The printed precision reflects how well the imbalance and wall features
# alone detect the injected episodes.
#
# **Why the spoof precision is lower than the wash precision.** The wash detector
# reaches precision 1.00 on blatant injection because all five of its features move
# together and strongly in the same direction. The spoof score uses only two features
# (imbalance z and wall ratio), and both can also be triggered by natural volatility
# clusters and by genuine institutional orders arriving on one side. Imbalance z fires
# whenever the book is lopsided for any reason; wall ratio fires whenever one large
# resting order appears, whether it is a spoof or a patient institutional bid. The
# result is a higher false-positive rate, and the precision figure printed above
# reflects this honestly. Two improvements would raise precision: (1) an evaporation
# gate (do not count an episode as a spoof unless the wall disappears unexecuted) and
# (2) requiring that price move *away* from the wall while it stands. Neither can be
# applied cleanly at 1-second snapshot resolution, which is why the caveat in Section 5
# matters.
#
# > **What to look for.**
# > - **Imbalance |z| above 2.5 sustained for several snapshots** marks a lopsided book
# >   worth attention.
# > - **Wall ratio above about 5** says the largest displayed level is far outside its
# >   recent norm (deep books on majors rarely get there; thin alt books do, so always
# >   calibrate per instrument).
# > - The triple of **wall appears, price leans away, wall evaporates unexecuted** is
# >   the full spoof cycle.
# > - In message-data settings, the same behaviour shows up as an **order-to-trade
# >   ratio** far above peers (tens or hundreds of messages per fill, where ordinary
# >   market-making runs far lower); regulators treat persistent extreme ratios as a red
# >   flag worth a file, not as proof on their own.
#
# > **Key takeaway.** Spoofing is intent you can falsify: real orders are willing to
# > be filled, fake ones must die unexecuted. Watch the displayed book for size that
# > appears, pressures, and evaporates untested.

# %% [markdown]
# ## 5. The real order book, and an honest statement of its limits
#
# Now the same features on a real book. The keyless `depth` endpoint serves
# *snapshots* of the visible book, so `src/data.py` polls it on a fixed cadence (here
# 20 levels roughly every 1.5 seconds for two minutes, cached to Parquet so re-runs
# are offline). Before looking, the honesty paragraph this section owes you:
#
# **What snapshot polling cannot see.** Prosecuted spoofing operates at millisecond
# timescales; orders can rest for under a tenth of a second. Between two of our
# snapshots a spoofer could place, profit and cancel a hundred times over, entirely
# invisibly. Real surveillance teams consume order-by-order message feeds (and
# regulators can demand complete audit trails; the Sarao case analysis ran on exactly
# such data). What snapshot polling gives us is the *shape* of the metrics on a real,
# deep, almost certainly honest book: a two-minute calibration of normal, not a
# surveillance system. Read everything below in that spirit.

# %%
# --- REAL DATA: poll the visible BTCUSDT book (cached after first run) --------
rbook = poll_depth("BTCUSDT", seconds=120, every=1.5, levels=20)
rbid = [c for c in rbook if c.startswith("bid_sz")]
rask = [c for c in rbook if c.startswith("ask_sz")]
print(f"{len(rbook)} snapshots of 20 levels per side, "
      f"{rbook.index[0]:%Y-%m-%d %H:%M:%S} -> {rbook.index[-1]:%H:%M:%S} UTC")

bd, ad = rbook[rbid].sum(axis=1), rbook[rask].sum(axis=1)
imb = (bd - ad) / (bd + ad)
z_imb_r = trailing_z(imb, win=40, minp=20)
biggest = rbook[rbid + rask].max(axis=1)
wall_r = biggest / biggest.rolling(40, min_periods=20).median().shift(1)

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
axes[0].plot(rbook.index, rbook["bid_px_0"], color=PALETTE["green"], linewidth=1.0,
             label="best bid")
axes[0].plot(rbook.index, rbook["ask_px_0"], color=PALETTE["red"], linewidth=1.0,
             label="best ask")
axes[0].legend(); panel(axes[0], "Top of book (USDT)")
axes[1].plot(rbook.index, bd, color=PALETTE["green"], linewidth=1.0, label="bid depth")
axes[1].plot(rbook.index, ad, color=PALETTE["red"], linewidth=1.0, label="ask depth")
axes[1].legend(); panel(axes[1], "Visible depth, 20 levels per side (BTC)")
axes[2].plot(rbook.index, z_imb_r, color=PALETTE["ink"], linewidth=1.0)
for lvl in (2.5, -2.5):
    axes[2].axhline(lvl, color=PALETTE["grey"], linestyle="--", linewidth=1)
panel(axes[2], "Depth-imbalance z (same code as the synthetic detector)")
axes[2].set_xlabel("UTC time")
gtitle(fig, "Two minutes of the real BTCUSDT book (Binance public depth, keyless)")
save(fig, "01_real_book.png"); plt.show()

# %%
# Evaporation without execution, price-level version: a large displayed level whose
# size collapses between snapshots while the touch never reached its price. At 1.5s
# resolution this is an approximation (price may have touched and retreated between
# polls), which is exactly the resolution caveat above.
def evaporation_events(bk, levels=20, drop=0.5, big=3.0):
    events = []
    med_sz = bk[[f"bid_sz_{i}" for i in range(levels)]
                + [f"ask_sz_{i}" for i in range(levels)]].stack().median()
    for k in range(1, len(bk)):
        r0, r1 = bk.iloc[k - 1], bk.iloc[k]
        for side, sgn in [("bid", 1), ("ask", -1)]:
            now = {r1[f"{side}_px_{i}"]: r1[f"{side}_sz_{i}"] for i in range(levels)}
            for i in range(levels):
                px, sz = r0[f"{side}_px_{i}"], r0[f"{side}_sz_{i}"]
                if sz < big * med_sz:
                    continue                       # only walls are interesting
                touched = (max(r0["bid_px_0"], r1["bid_px_0"]) >= px if side == "ask"
                           else min(r0["ask_px_0"], r1["ask_px_0"]) <= px)
                if not touched and now.get(px, 0.0) < (1 - drop) * sz:
                    events.append({"time": bk.index[k], "side": side, "price": px,
                                   "size_before": sz, "size_after": now.get(px, 0.0)})
    return pd.DataFrame(events)

ev = evaporation_events(rbook)
fig, ax = plt.subplots()
ax.plot(rbook.index, wall_r, color=PALETTE["ink"], linewidth=1.1)
ax.axhline(5, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="wall ratio = 5")
if len(ev):
    ax.scatter(ev["time"], np.full(len(ev), wall_r.dropna().min()), marker="^",
               s=40, color=PALETTE["amber"], label="evaporation w/o execution", zorder=3)
titled(ax, "Wall ratio on the real book, evaporation events marked",
       "Largest displayed level vs its recent norm. BTCUSDT, 20 levels, ~1.5s snapshots.")
ax.set_ylabel("Wall ratio"); ax.legend()
save(fig, "01_real_walls.png"); plt.show()

print(f"Unexecuted-evaporation events found (size > 3x median level, drop > 50%): {len(ev)}")
if len(ev):
    print(ev.head(5).to_string(index=False))
print(f"Imbalance z beyond +/-2.5 in {int((z_imb_r.abs() > 2.5).sum())} "
      f"of {int(z_imb_r.notna().sum())} scored snapshots")

# %% [markdown]
# **A policed major's book reads near-flat on all three features.** In general:
# imbalance z stays mostly inside the bands; wall ratio rarely strays far above its
# norm; large unexecuted evaporations are few or none. Whatever small counts the run
# above prints are your live calibration of those baselines. Every run differs, and the
# printed numbers are the ones that matter, not any expectation written here.
#
# Large resting size on a major's book is usually *real* institutional interest or
# market-making inventory, which is why the wall ratio alone convicts nobody.
#
# The books that reward this toolkit are not BTC's. Displayed-size games persist in
# thin alt pairs, where one wall can be most of the visible book, and on venues without
# surveillance teams. A snapshot poller like ours, run continuously rather than for two
# minutes, genuinely earns its keep as a first-pass screen in those markets.
#
# > **Key takeaway.** The free book shows you shape, not microstructure truth. Use it
# > to learn baselines and to screen thin markets, and be honest that message-level
# > surveillance is a different instrument class.

# %% [markdown]
# ## 6. The decision-time rule, previewed
#
# **Look-ahead leakage produces systematically inflated precision.** A detector that
# consults information from *after* the moment it claims to ring is not a smoke alarm
# but a fire investigator with a backdated report. The inflation is large, systematic
# and embarrassingly common in published backtests of "detection" systems. Every
# feature in this notebook was standardised against a **strictly prior** window
# (`trailing_z` shifts its yardstick by one bucket before comparing), and that single
# design decision is what makes the printed precision and recall honest.
#
# One subtle look-ahead point worth naming here: the "truth" label used above
# classifies a five-minute bucket as wash if more than 20% of its volume is injected
# wash, using the complete bucket. A real-time detector cannot know the bucket's wash
# fraction until after it ends. The trailing-z design already bakes in a one-bucket lag
# on the yardstick; the truth label itself can only be assigned in retrospect. This is
# fine for evaluation, but it is why "decision-time" means looking at the alert
# timestamp (the bucket end) rather than the bucket start.
#
# Part 2 gives this its full treatment: the same labelled data scored by an honest
# detector, a subtly leaky one and a flagrantly leaky one, with precision-recall curves
# showing exactly how much detection skill the leak manufactures from nothing.
#
# > **Key takeaway.** An alert is only real if everything it used existed when it
# > fired. Build the lag into the code, not into a footnote.

# %% [markdown]
# ## Further reading and resources
#
# Grouped by topic, originals first, practitioner material after. Links were checked
# in June 2026; papers are cited with venue and year so they remain findable if a URL
# rots.
#
# **Regulation and case law**
# - Regulation (EU) No 596/2014 on market abuse (MAR). The EU's definition of market
#   manipulation, including fictitious devices and false or misleading signals, which
#   is precisely what wash trading and spoofing are.
#   https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32014R0596
# - Regulation (EU) 2023/1114 on markets in crypto-assets (MiCA), Title VI of which
#   extends market-abuse prohibitions to crypto-assets.
#   https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX%3A32023R1114
# - Dodd-Frank Wall Street Reform and Consumer Protection Act (2010), s. 747, amending
#   CEA s. 4c(a)(5): the first explicit federal anti-spoofing provision in US law.
# - FCA Market Watch newsletters: the UK regulator's running commentary on market
#   conduct and surveillance practice, including spoofing and layering cases.
#   https://www.fca.org.uk/publications/newsletters/market-watch
# - United States v. Coscia: the first US criminal conviction for spoofing under the
#   Dodd-Frank anti-spoofing provision (2015). Department of Justice press release:
#   https://www.justice.gov/opa/pr/high-frequency-trader-convicted-federal-court-chicago-first-federal-prosecution-spoofing
# - IOSCO (2023), "Policy Recommendations for Crypto and Digital Asset Markets",
#   the global securities-regulator baseline for crypto market integrity.
#   https://www.iosco.org/library/pubdocs/pdf/IOSCOPD747.pdf
#
# **Wash trading in crypto**
# - Cong, L. W., Li, X., Tang, K. and Yang, Y. (2023), "Crypto Wash Trading",
#   *Management Science* 69(11). The landmark study: Benford tests, size clustering
#   and tail analysis across dozens of exchanges. Working-paper version:
#   https://www.nber.org/papers/w30783
# - Aloosh, A. and Li, J. (2024), "Direct Evidence of Bitcoin Wash Trading",
#   *Management Science*. Uses leaked internal exchange data, so the wash labels are
#   real rather than inferred. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3362153
# - Le Pennec, G., Fiedler, I. and Ante, L. (2021), "Wash trading at cryptocurrency
#   exchanges", *Finance Research Letters* 43.
#   https://doi.org/10.1016/j.frl.2021.101982
# - Bitwise Asset Management (2019), presentation to the SEC on the real spot market
#   for Bitcoin: the famous analysis arguing most reported BTC volume was not real.
#   https://www.sec.gov/comments/sr-nysearca-2019-01/srnysearca201901-5164833-183434.pdf
#
# **Spoofing and manipulation theory**
# - Allen, F. and Gale, D. (1992), "Stock-Price Manipulation", *Review of Financial
#   Studies* 5(3), 503-529. The canonical taxonomy: action-based, information-based
#   and trade-based manipulation. https://doi.org/10.1093/rfs/5.3.503
# - Kyle, A. S. (1985), "Continuous Auctions and Insider Trading", *Econometrica*
#   53(6), 1315-1335. The foundational model of how informed trading moves prices and
#   why the market-maker widens the spread in response; the theoretical grounding for
#   the Amihud feature. https://doi.org/10.2307/1913210
# - Kyle, A. S. and Viswanathan, S. (2008), "How to Define Illegal Price
#   Manipulation", *American Economic Review* 98(2), 274-279.
#   https://doi.org/10.1257/aer.98.2.274
# - Lee, E. J., Eom, K. S. and Park, K. S. (2013), "Microstructure-based manipulation:
#   Strategic behavior and performance of spoofing traders", *Journal of Financial
#   Markets* 16(2). Empirical anatomy of spoofing on the Korea Exchange.
#   https://doi.org/10.1016/j.finmar.2012.05.004
# - Cartea, Á., Jaimungal, S. and Wang, Y. (2020), "Spoofing and Price Manipulation
#   in Order-Driven Markets", *Applied Mathematical Finance* 27(1-2). A model of how
#   spoofing distorts optimal execution.
#
# **Microstructure background**
# - Cartea, Á., Jaimungal, S. and Penalva, J. (2015), *Algorithmic and High-Frequency
#   Trading*, Cambridge University Press. The standard graduate text behind the book
#   dynamics and order-flow ideas used here.
# - Harris, L. (2003), *Trading and Exchanges: Market Microstructure for
#   Practitioners*, Oxford University Press. Chapter-length plain-English treatments
#   of manipulation, bluffing and market integrity.
# - Amihud, Y. (2002), "Illiquidity and stock returns: cross-section and time-series
#   effects", *Journal of Financial Markets* 5(1). The impact-per-volume ratio our
#   wash detector inverts. https://doi.org/10.1016/S1386-4181(01)00024-6
#
# **Tools and data**
# - Binance spot API documentation (klines, aggTrades and depth endpoints behind
#   `src/data.py`): https://developers.binance.com/docs/binance-spot-api-docs
# - pandas documentation: https://pandas.pydata.org/docs/

# %% [markdown]
# ## Recap
#
# Two detectors built, two disciplines enforced throughout.
#
# The wash detector turned five features -- bucket volume, Amihud price impact,
# modal-size share, side alternation, and arrival-gap CV, with Benford conformity
# plotted as a standalone diagnostic -- into a composite score, standardised each
# against a strictly trailing robust yardstick, and scored against injected ground
# truth before running, unchanged, on sixty thousand real Binance trades for a major
# and a meme major.
#
# The spoof detector turned three book features -- imbalance lean, the wall, and
# evaporation without execution -- into a composite score, found the injected episodes
# in a synthetic book, and then read two minutes of the real BTCUSDT book with its
# resolution limits stated plainly rather than papered over.
#
# Two disciplines ran through everything: synthetic data is what gives a detector
# ground truth to be scored against, and decision-time information is what makes that
# score honest. Part 2 takes both seriously at scale: pump-and-dump detection, abuse
# injected at graded intensities, precision-recall curves, the leakage experiment, and
# the ranked alert queue a compliance reviewer would actually work.
