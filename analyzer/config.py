# ----------------------------------------------------------------------
#  Centralized constants (formerly scattered magic numbers)
# ----------------------------------------------------------------------

# Two-sleeve scoring: a stock qualifies for the buy watchlist only when it
# ranks at least this high (cross-sectional percentile, 0–1) in BOTH the
# quality and value sleeves. Replaces the old single-spearman qualify gate.
SLEEVE_GATE_MIN = 0.4

# Metric-to-sleeve assignment. Every status column in the SummaryManager
# template must appear in exactly one sleeve — enforced by tests/test_sleeves.py.
# QUALITY = "is this a solid, well-run business"; VALUE = "is it cheaply priced
# / shareholder-friendly".
#
# Four metrics were removed outright rather than down-weighted:
#   dividend yield          - measured IC -0.026 over 7 fiscal years (p=0.76),
#                             i.e. nothing, even after its look-ahead leak was
#                             fixed. Note the forward target already includes
#                             dividends, so this says yield does not predict
#                             *total* return -- not that dividends don't count.
#   earnings quality        - Avanza exposes no historical OCF series, so the
#                             column is permanently all-NaN in the panel.
#   revenue/eps yoy hit-rate- 0% coverage in the panel.
#
# The last three are the important case: all are ~100% populated *live*, so
# they were shifting the live ranking while contributing exactly nothing to the
# backtest that validated it. Removing them makes the running system the one
# that was actually measured, rather than a superset of it.
QUALITY_METRICS = [
    "piotroski f-score status", "roe_de ratio status",
    "net debt - ebitda status", "net margin vs avg status", "roe vs avg status",
    "gross margin stability status", "revenue y cagr status", "eps y cagr status",
    "revenue trend year status",
]
VALUE_METRICS = [
    "fcfy_pe ratio status", "cagr_pe ratio status", "roe_pe ratio status",
    "dividend growth status", "price momentum status",
]

# Minimum companies a fiscal year must have (with a usable forward return)
# before its cross-section counts as evidence. Deliberately the same number
# _quintile_spread uses to switch from terciles to quintiles: below it, a
# "quintile spread" is really a 3-vs-3 comparison.
#
# Where this bit, historically: before --backfill-prices, FY2021 had only 9
# companies -- the live OHLC window started mid-2021, so only off-cycle
# reporters got a price anchor. That year scored IC=+0.867 / spread=+41.6% off
# three US mega-caps beating two Nordic small-caps, and dragged the reported
# mean IC from +0.038 to +0.203.
#
# The Yahoo backfill fixed that specific year (FY2021 now has 122 companies);
# on the current panel the floor drops FY2018, which has 3. The guard stays --
# the failure mode is structural, not tied to one year.
MIN_CROSS_SECTION = 25

# A fiscal year must also cover this fraction of the companies that *have*
# fundamentals that year. Size alone is not enough: a partial Yahoo price
# backfill gives the earliest years a forward return for only the backfilled
# subset, which clears MIN_CROSS_SECTION while being a biased sample rather
# than the universe (observed: FY2019 had 27 companies, all of them large-cap
# names from a 30-symbol partial backfill, against 87 with fundamentals).
MIN_YEAR_COVERAGE = 0.60

# Trading days of close history averaged before a price is used as the
# denominator of a valuation ratio. FCF yield's market cap is the only
# remaining consumer -- dividend yield was the other, and has since been
# removed from scoring outright (see the QUALITY_METRICS comment above).
# Spot price made those two metrics the only fast-moving inputs in an otherwise
# annual-report-driven score, and with ranks 19-25 of the watchlist packed
# inside 0.65 points, that noise alone reshuffled the bottom of the list every
# week. 60 days ~ one quarter: enough to damp the week-to-week move, short
# enough that a real repricing still shows up within a rebalance cycle.
#
# Deliberately NOT applied to `price momentum status` (which must track spot
# against its own SMA200 -- that comparison *is* the metric) nor to the NAV
# discounts (already a 30-day mean, and left alone by decision).
PRICE_SMOOTHING_WINDOW = 60

# Share of the final ranking key taken by price momentum, the rest going to the
# fundamental composite. Both sides enter as within-cross-section percentile
# ranks, because `points` spans roughly -6..+14 while momentum is a fraction in
# -0.08..+0.24 -- averaging the raw numbers would hand the ranking to whichever
# happens to have the wider numeric spread.
#
# 0.5 is not fitted, and deliberately so: with 7 annual observations any fitted
# split is noise (the weight optimizer has been rejected three times, the
# permutation p climbing 0.199 -> 0.408 -> 0.512). Equal weight between two
# comparably predictive, weakly correlated signals is the defensible default.
#
# Measured on the current panel (7 fiscal years, SEK total return, refreshed
# 2026-08-25), top-25 basket mean excess return: fundamentals alone +2.59%/yr
# (p=0.495, 4 of 7 years), momentum alone +6.82%/yr (p=0.144, 5 of 7, and the
# metric most flattered by survivorship bias), the 50/50 blend +6.36%/yr
# (p=0.146, 4 of 7).
#
# An earlier revision of this comment called the blend "the most consistent of
# the three" on 6-of-7 years. On the rebuilt panel (Yahoo adjusted closes,
# SEK-converted) that is no longer true -- momentum alone is nominally more
# consistent on the basket. The case for the blend now rests on the *ordering*,
# where it is the best of the three (IC +0.118, positive 7 of 7, p=0.052,
# against momentum's +0.112 and fundamentals' +0.081), plus the point above
# that momentum is precisely the signal survivorship bias inflates most. Do not
# read the basket numbers as favouring pure momentum: they are 7 observations
# with p-values around 0.15, and the tail is the noisiest thing measured here.
#
# Momentum stays inside the fundamental composite as well, so its effective
# weight is 0.5 + 0.5*(1/21) ~ 0.52. Stripping it out scored the same on IC
# but worse on the basket (+4.65 vs +5.90%/yr, on the panel as it stood
# when that variant was tested), and would have forced
# `price momentum status` out of the VALUE sleeve for no measured gain.
MOMENTUM_BLEND_WEIGHT = 0.5

# Tickers excluded from the main analysis loop.
# 1640718 — unidentified; original reason for exclusion unknown (not
# recoverable from the repo or git history), kept from prior behavior.
EXCLUDED_TICKER_IDS = {"1640718"}

# Sectors excluded from the universe entirely.
#
# Investment companies (Investor, Industrivärden, Kinnevik, Latour,
# Lundbergföretagen, Öresund) used to be scored through a separate template
# carrying three NAV-discount metrics no other company had. That meant they
# were scored on 8 metrics against everyone else's ~17 -- and `points`, a *sum*
# of weighted metric scores, was then ranked across both groups for the same 25
# watchlist slots. Summing 8 things and 17 things and comparing the totals is
# the same two-ranking-regimes defect that scoring the two pools separately
# used to cause.
#
# It had also never been measured: panel._iter_fiscal_years derives report
# dates from `revenue_year`, which their snapshots do not carry, so they
# produced zero panel rows and every backtest number in this repo described the
# other companies only. Excluding them makes the running system the one that
# was actually validated.
#
# Excluded rather than routed through the regular template, because their
# snapshots also lack de_ratio, eps_quarter, revenue_quarter and
# netDebtEbitdaRatio -- they would score on a handful of metrics and go on
# competing, which is the same defect wearing a quieter hat.
EXCLUDED_SECTORS = {"Investmentbolag"}

# Core-satellite. The screener's stocks are a satellite next to index funds,
# and frontier.py optimises the satellite for the *total* portfolio, so a stock
# that moves like the funds earns little weight however good it looks alone.
# Live, the core is whatever funds sit on the Avanza account CORE_ACCOUNT,
# weighted by today's market value (main._core_holdings), so it drifts with
# the funds rather than with a hand-kept table. CORE_MIX (orderbook id ->
# share) is the fallback when that account cannot be read, and the fixed mix
# --evaluate backtests against: roughly the account as of 2026-11.
CORE_ACCOUNT = "Fonder"
CORE_MIX = {"878733": 0.50, "693833": 0.25, "1041067": 0.25}
CORE_LABEL = "50% Avanza Global + 25% Aktiespararna Direktavkastning + 25% Avanza Europa"
SATELLITE_SHARE = 0.30
# Most of the satellite any one sector may hold, in both A and B. Sector =
# the top of Avanza's three levels (8 in the universe: "Hälsovård", "Finans",
# "Industri", ...), so pharma and medtech share one allowance. The weekly
# covariance sees a shared-shock risk (drug pricing, a patent cliff) only if
# it happened inside the lookback, so it is capped explicitly. At 20% the
# satellite needs at least 5 sectors; a one-stock sector holds at most the
# 15% stock cap.
SECTOR_CAP = 0.20

# Withholding tax lost on an ISK, as a fraction of the dividend, by the
# issuer's domicile (ISIN prefix). On an ISK foreign withholding can be
# credited against the year's schablonskatt only up to the treaty rate
# (mostly 15%), so what is lost is the statutory rate minus that -- unless
# reclaimed from the foreign tax authority, which is not assumed. Sweden has
# no withholding; the US (with W-8BEN) withholds exactly the creditable 15%;
# the UK withholds nothing. Statutory rates, not Avanza's actual practice per
# country -- check Avanza's withholding page and adjust here. Only the
# max-Sharpe portfolio reads this (frontier.withholding_drag): it lowers a
# stock's expected return by dividend yield x loss rate.
WITHHOLDING_LOSS = {
    "NO": 0.10,      # 25% statutory, 15% treaty
    "DK": 0.12,      # 27% statutory, 15% treaty
    "DE": 0.11375,   # 26.375% statutory, 15% treaty
    "FI": 0.20,      # up to 35% via a nominee account, 15% treaty
    "CH": 0.20,      # 35% statutory, 15% treaty
}
