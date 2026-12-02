"""The AI Engineering Stack.
Chapter 26 - Building the Analytical Core.

Implements the deterministic analytical core for the local OANDA-based
trading-signal capstone. The module covers synthetic data acquisition,
candle caching to avoid redundant fetches,
feature engineering (returns, momentum, volatility, z-scores),
cross-instrument correlations, an augmented Engle-Granger cointegration
diagnostic with multiple-testing correction, deterministic signal
scoring, and a stability proxy stored in the legacy confidence field.
The core contains no LLM calls: its analytical functions are
reproducible from versioned inputs.

Run from the project root:

    python code/chapters/ch26_analytical_core.py

The sketch generates synthetic candle data with a local random number
generator, so no OANDA credentials or network access are required.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from inspect import signature
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint

# ------------------------------------------------------------------
# Module-level parameters (exposed for narrative consistency)
# ------------------------------------------------------------------
SYMBOLS = (
    "EUR_USD",
    "GBP_USD",
    "USD_JPY",
    "AUD_USD",
    "USD_CAD",
    "EUR_GBP",
    "EUR_JPY",
    "GBP_JPY",
    "XAU_USD",
)
N_CANDLES = 120  # synthetic history length per instrument
LOOKBACK = 20  # rolling-window length for momentum and volatility
CORR_WINDOW = 60  # rolling-window length for correlation matrix
COINT_WINDOW = 80  # window length for cointegration tests
SCORE_THRESHOLD = 0.6  # minimum score for an actionable signal
CONFIDENCE_THRESHOLD = 0.6  # minimum confidence for an actionable signal
RNG_SEED = 42  # local RNG seed for reproducible synthetic data


# ------------------------------------------------------------------
# Deterministic instrument-to-seed mapping
# ------------------------------------------------------------------
# Explicit offsets pin each canonical instrument to a fixed RNG stream
# so synthetic candles are reproducible across Python processes. The
# built-in hash() function randomizes string hashing per process via
# PYTHONHASHSEED, which would make the analytical core's output
# process-unstable and break the Chapter 28 regression baselines. The
# mapping below is version-controlled and stable across releases.
INSTRUMENT_SEED_OFFSETS: dict[str, int] = {
    "EUR_USD": 0,
    "GBP_USD": 1,
    "USD_JPY": 2,
    "AUD_USD": 3,
    "USD_CAD": 4,
    "EUR_GBP": 5,
    "EUR_JPY": 6,
    "GBP_JPY": 7,
    "XAU_USD": 8,
}


def _instrument_seed_offset(instrument: str) -> int:
    """Return a process-stable integer offset for an instrument name.

    Canonical instruments use the explicit, version-controlled offsets
    in ``INSTRUMENT_SEED_OFFSETS`` so the synthetic universe is pinned
    across releases. Ad hoc instrument names fall back to a SHA-256
    derived offset, which is deterministic across Python processes
    unlike the built-in ``hash`` function.
    """
    explicit = INSTRUMENT_SEED_OFFSETS.get(instrument)
    if explicit is not None:
        return explicit
    digest = hashlib.sha256(instrument.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 10000


# ------------------------------------------------------------------
# Data acquisition: synthetic candle generator (sketch mode)
# ------------------------------------------------------------------
def synthetic_candles(
    instrument: str,
    n: int = N_CANDLES,
    seed: int = RNG_SEED,
) -> pd.DataFrame:
    """Return reproducible synthetic daily candles for one instrument.

    The generator uses a local RNG seeded by a deterministic
    instrument-to-seed offset so each instrument gets a distinct but
    reproducible path that is stable across Python processes. The
    offset comes from ``INSTRUMENT_SEED_OFFSETS`` for canonical
    instruments and from a SHA-256-derived value for ad hoc names,
    never from the built-in ``hash`` function, which is randomized
    per process. The price level is chosen per instrument so the
    synthetic universe spans a realistic range of scales.
    """
    rng = np.random.default_rng(seed + _instrument_seed_offset(instrument))
    levels = {
        "EUR_USD": 1.0850,
        "GBP_USD": 1.2700,
        "USD_JPY": 150.00,
        "AUD_USD": 0.6600,
        "USD_CAD": 1.3500,
        "EUR_GBP": 0.8550,
        "EUR_JPY": 162.00,
        "GBP_JPY": 190.00,
        "XAU_USD": 2050.0,
    }
    base = levels.get(instrument, 1.0000)
    drift = rng.normal(0.0, 0.0005)
    noise = rng.normal(0.0, 0.004, size=n)
    log_ret = drift + noise
    log_price = np.log(base) + np.cumsum(log_ret)
    close = np.exp(log_price)
    open_ = np.concatenate([[base], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    volume = rng.integers(500, 5000, size=n).astype(float)
    idx = pd.bdate_range("2027-01-04", periods=n)
    return pd.DataFrame(
        {
            "o": open_,
            "h": high,
            "l": low,
            "c": close,
            "volume": volume,
            "complete": np.ones(n, dtype=bool),
        },
        index=idx,
    )


class DataAcquisition:
    """Synthetic implementation of the candle-acquisition interface."""

    def __init__(self, sketch: bool = True) -> None:
        self._sketch = sketch

    def fetch(
        self, instrument: str, granularity: str = "D",
    ) -> pd.DataFrame:
        """Return a candle DataFrame for one instrument."""
        if not instrument.strip():
            raise ValueError("instrument must be nonempty")
        if not granularity.strip():
            raise ValueError("granularity must be nonempty")
        if self._sketch:
            return synthetic_candles(instrument)
        msg = "no network acquisition adapter is configured"
        raise RuntimeError(msg)


# ------------------------------------------------------------------
# Candle cache: avoid redundant fetches and fingerprint cached data
# ------------------------------------------------------------------
@dataclass(frozen=True)
class CacheEntry:
    """One cached candle set with metadata."""

    key: str
    candles: pd.DataFrame
    row_count: int
    fingerprint: str


class CandleCache:
    """Keyed cache that short-circuits redundant data fetches.

    The cache key combines the instrument, the granularity, and the
    candle count, so a request for the same data returns the cached
    copy instead of triggering a new network call. The cache is
    deliberately simple: it stores one entry per key and does not
    expire entries on its own, because the scheduler controls when
    a refresh is needed.
    """

    def __init__(self, acquisition: DataAcquisition) -> None:
        self._acquisition = acquisition
        self._store: dict[str, CacheEntry] = {}
        self._hits = 0
        self._misses = 0
        self._last_source: dict[str, str] = {}

    @staticmethod
    def _fingerprint(candles: pd.DataFrame) -> str:
        """Return a stable digest for the cached dataset."""
        hashed = pd.util.hash_pandas_object(candles, index=True).values
        return hashlib.sha256(hashed.tobytes()).hexdigest()

    def get(
        self, instrument: str, granularity: str = "D",
    ) -> pd.DataFrame:
        """Return cached candles or fetch and cache them."""
        key = f"{instrument}|{granularity}|{N_CANDLES}"
        if key in self._store:
            entry = self._store[key]
            self._hits += 1
            self._last_source[key] = "cache"
            return entry.candles.copy(deep=True)
        candles = self._acquisition.fetch(instrument, granularity)
        stored = candles.copy(deep=True)
        self._store[key] = CacheEntry(
            key=key,
            candles=stored,
            row_count=len(stored),
            fingerprint=self._fingerprint(stored),
        )
        self._misses += 1
        self._last_source[key] = "fetch"
        return stored.copy(deep=True)

    def source_for(self, instrument: str, granularity: str = "D") -> str:
        """Return whether the most recent access fetched or hit the cache."""
        key = f"{instrument}|{granularity}|{N_CANDLES}"
        return self._last_source.get(key, "unknown")

    def invalidate(self, instrument: str, granularity: str = "D") -> None:
        """Remove one entry so the next get triggers a fresh fetch."""
        key = f"{instrument}|{granularity}|{N_CANDLES}"
        self._store.pop(key, None)
        self._last_source.pop(key, None)

    def stats(self) -> dict[str, Any]:
        """Return a summary of cache contents for inspection."""
        return {
            "entries": len(self._store),
            "hits": self._hits,
            "misses": self._misses,
            "instruments": sorted(
                {e.key.split("|")[0] for e in self._store.values()}
            ),
        }


# ------------------------------------------------------------------
# Feature engineering: deterministic transformations of raw candles
# ------------------------------------------------------------------
# Default feature set returned when the candle history is too short
# to compute a feature meaningfully. The defaults are neutral and
# deterministic: zero momentum and volatility, a mid-point RSI, and a
# zero range fraction. Returning these instead of NaN or a crash keeps
# the downstream signal scorer and confidence estimator well-defined
# even when a fetch returns empty or degenerate candle data.
INSUFFICIENT_DATA_DEFAULTS: dict[str, float] = {
    "data_ready": 0.0,
    "momentum": 0.0,
    "volatility": 0.0,
    "momentum_z": 0.0,
    "rsi": 50.0,
    "range_fraction": 0.0,
    "last_close": 0.0,
}


def compute_features(candles: pd.DataFrame) -> dict[str, float]:
    """Return a feature dictionary derived from one candle DataFrame.

    All features are deterministic functions of the candle data.
    No random noise, no model calls, and no external state are
    involved, so the same candles always produce the same features.

    When the candle history is too short to compute a feature
    meaningfully (an empty frame, a single row, or a window with
    fewer than two returns), the function returns the deterministic
    ``INSUFFICIENT_DATA_DEFAULTS`` rather than crashing or propagating
    NaN values. The last close is reported when at least one row is
    available and falls back to 0.0 for an empty frame.
    """
    required = {"h", "l", "c"}
    missing = required - set(candles.columns)
    if missing:
        raise ValueError(f"candle data is missing columns: {sorted(missing)}")
    working = candles
    if "complete" in working.columns:
        working = working.loc[working["complete"].astype(bool)]
    if len(working) == 0:
        return dict(INSUFFICIENT_DATA_DEFAULTS)

    close = working["c"].astype(float)
    high = working["h"].astype(float)
    low = working["l"].astype(float)
    values = np.column_stack([close.to_numpy(), high.to_numpy(), low.to_numpy()])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("candle prices must be finite and positive")

    # Last close is reportable whenever at least one row exists.
    features = dict(INSUFFICIENT_DATA_DEFAULTS)
    features["last_close"] = float(close.iloc[-1])
    features["data_ready"] = float(len(close) >= LOOKBACK * 2)

    # Log returns need at least two rows; otherwise return the
    # neutral defaults with the real last close populated.
    if len(close) < 2:
        return features

    log_ret = np.log(close / close.shift(1)).dropna()

    # Momentum: cumulative log return over the lookback window
    momentum = float(log_ret.tail(LOOKBACK).sum())

    # Volatility: annualized std of log returns over the lookback.
    # std(ddof=1) is NaN when fewer than two returns are available,
    # so guard explicitly and fall back to 0.0.
    vol_series = log_ret.tail(LOOKBACK).std(ddof=1)
    vol = (
        float(vol_series * np.sqrt(252))
        if not np.isnan(vol_series)
        else 0.0
    )

    # Z-score of recent momentum vs a longer window
    rolling_mom = log_ret.rolling(LOOKBACK).sum().dropna()
    if len(rolling_mom) >= LOOKBACK:
        mom_z = float(
            (rolling_mom.iloc[-1] - rolling_mom.mean())
            / max(rolling_mom.std(ddof=1), 1e-12)
        )
    else:
        mom_z = 0.0

    # RSI-like oscillator bounded in [0, 1]
    delta = close.diff().dropna()
    gains = float(delta.clip(lower=0).tail(LOOKBACK).mean())
    losses = float((-delta.clip(upper=0)).tail(LOOKBACK).mean())
    if losses > 0:
        rs = gains / losses
        rsi = 100.0 - 100.0 / (1.0 + rs)
    elif gains > 0:
        rsi = 100.0
    else:
        rsi = 50.0

    # Recent range fraction (high-low relative to close)
    recent_range = float(
        (high.tail(LOOKBACK) - low.tail(LOOKBACK)).mean()
        / max(close.tail(LOOKBACK).mean(), 1e-12)
    )
    if np.isnan(recent_range):
        recent_range = 0.0

    features.update(
        {
            "momentum": momentum,
            "volatility": vol,
            "momentum_z": mom_z,
            "rsi": rsi,
            "range_fraction": recent_range,
        }
    )
    return features


def feature_table(
    cache: CandleCache, instruments: tuple[str, ...] = SYMBOLS,
) -> pd.DataFrame:
    """Return a feature table with one row per instrument."""
    rows: list[dict[str, Any]] = []
    for inst in instruments:
        candles = cache.get(inst)
        feat = compute_features(candles)
        feat["instrument"] = inst
        rows.append(feat)
    return pd.DataFrame(rows).set_index("instrument")


# ------------------------------------------------------------------
# Correlations: rolling correlation of log returns across instruments
# ------------------------------------------------------------------
def returns_panel(
    cache: CandleCache, instruments: tuple[str, ...] = SYMBOLS,
) -> pd.DataFrame:
    """Return a DataFrame of log returns with one column per instrument."""
    cols: dict[str, pd.Series] = {}
    for inst in instruments:
        candles = cache.get(inst)
        if "complete" in candles.columns:
            candles = candles.loc[candles["complete"].astype(bool)]
        cols[inst] = np.log(candles["c"] / candles["c"].shift(1))
    panel = pd.DataFrame(cols)
    panel = panel.dropna(how="all")
    return panel


def correlation_matrix(
    cache: CandleCache,
    instruments: tuple[str, ...] = SYMBOLS,
    window: int = CORR_WINDOW,
) -> pd.DataFrame:
    """Return the trailing correlation matrix of log returns."""
    rets = returns_panel(cache, instruments)
    corr = rets.tail(window).corr()
    return corr


# ------------------------------------------------------------------
# Cointegration: simplified Engle-Granger two-step test
# ------------------------------------------------------------------
@dataclass
class CointegrationResult:
    """Outcome of an augmented Engle-Granger cointegration diagnostic."""

    pair: str
    beta: float
    adf_stat: float
    p_value: float
    adjusted_p_value: float
    critical_value_5pct: float
    i1_precondition_met: bool
    is_cointegrated: bool
    half_life: float

    def summary(self) -> str:
        """Return a compact one-line summary of the test result."""
        if not self.i1_precondition_met:
            flag = "I(1) precondition not met"
        elif self.is_cointegrated:
            flag = "candidate after correction"
        else:
            flag = "not selected"
        return (
            f"{self.pair}: beta={self.beta:.4f} "
            f"AEG={self.adf_stat:.3f} p_adj={self.adjusted_p_value:.3f} "
            f"({flag}) "
            f"half_life={self.half_life:.1f}d"
        )


def _ols_residuals(y: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray]:
    """Run OLS y = alpha + beta * x and return (beta, residuals)."""
    X = np.column_stack([np.ones_like(x), x])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    beta = float(coef[1])
    resid = y - X @ coef
    return beta, resid


def _half_life(resid: np.ndarray) -> float:
    """Estimate the mean-reversion half-life from residuals (in bars)."""
    current = resid[1:]
    lag = resid[:-1]
    if np.std(lag) < 1e-12:
        return float("nan")
    X = np.column_stack([np.ones_like(lag), lag])
    coef, _, _, _ = np.linalg.lstsq(X, current, rcond=None)
    rho = float(coef[1])
    if not 0.0 < rho < 1.0:
        return float("nan")
    return float(-np.log(2) / np.log(rho))


def _adf_pvalue(series: np.ndarray) -> float:
    """Return an ADF p-value with stable tuple semantics across versions."""
    options: dict[str, Any] = {"autolag": "AIC"}
    if "result_object" in signature(adfuller).parameters:
        options["result_object"] = False
    return float(adfuller(series, **options)[1])


def _is_i1(series: np.ndarray, alpha: float = 0.05) -> bool:
    """Check: level nonstationary and first difference stationary."""
    if len(series) < 30 or np.std(series) < 1e-12:
        return False
    try:
        level_p = _adf_pvalue(series)
        diff_p = _adf_pvalue(np.diff(series))
    except ValueError:
        return False
    return level_p > alpha and diff_p < alpha


def cointegration_test(
    cache: CandleCache,
    y_instrument: str,
    x_instrument: str,
    window: int = COINT_WINDOW,
    alpha: float = 0.05,
) -> CointegrationResult:
    """Run statsmodels' augmented Engle-Granger test on an eligible pair."""
    y_frame = cache.get(y_instrument)
    x_frame = cache.get(x_instrument)
    if "complete" in y_frame.columns:
        y_frame = y_frame.loc[y_frame["complete"].astype(bool)]
    if "complete" in x_frame.columns:
        x_frame = x_frame.loc[x_frame["complete"].astype(bool)]
    y_candles = y_frame.tail(window)["c"].values
    x_candles = x_frame.tail(window)["c"].values
    if len(y_candles) < 20 or len(x_candles) < 20:
        return CointegrationResult(
            pair=f"{y_instrument}/{x_instrument}",
            beta=0.0,
            adf_stat=0.0,
            p_value=1.0,
            adjusted_p_value=1.0,
            critical_value_5pct=float("nan"),
            i1_precondition_met=False,
            is_cointegrated=False,
            half_life=float("nan"),
        )
    beta, resid = _ols_residuals(y_candles, x_candles)
    eligible = _is_i1(y_candles, alpha) and _is_i1(x_candles, alpha)
    if not eligible:
        return CointegrationResult(
            pair=f"{y_instrument}/{x_instrument}",
            beta=beta,
            adf_stat=0.0,
            p_value=1.0,
            adjusted_p_value=1.0,
            critical_value_5pct=float("nan"),
            i1_precondition_met=False,
            is_cointegrated=False,
            half_life=float("nan"),
        )
    statistic, p_value, critical_values = coint(
        y_candles,
        x_candles,
        trend="c",
        autolag="aic",
        return_results=False,
    )
    hl = _half_life(resid)
    return CointegrationResult(
        pair=f"{y_instrument}/{x_instrument}",
        beta=beta,
        adf_stat=float(statistic),
        p_value=float(p_value),
        adjusted_p_value=float(p_value),
        critical_value_5pct=float(critical_values[1]),
        i1_precondition_met=True,
        is_cointegrated=float(p_value) < alpha,
        half_life=hl,
    )


def scan_cointegration(
    cache: CandleCache,
    instruments: tuple[str, ...] = SYMBOLS,
    window: int = COINT_WINDOW,
    alpha: float = 0.05,
) -> list[CointegrationResult]:
    """Test all pairs and apply a Holm correction across the scan."""
    results: list[CointegrationResult] = []
    for i, y_inst in enumerate(instruments):
        for x_inst in instruments[i + 1:]:
            results.append(
                cointegration_test(cache, y_inst, x_inst, window, alpha)
            )
    if results:
        reject, adjusted, _, _ = multipletests(
            [result.p_value for result in results],
            alpha=alpha,
            method="holm",
        )
        for result, selected, adjusted_p in zip(
            results, reject, adjusted, strict=True
        ):
            result.adjusted_p_value = float(adjusted_p)
            result.is_cointegrated = bool(
                selected and result.i1_precondition_met
            )
    return results


# ------------------------------------------------------------------
# Signal scoring: deterministic rules that turn features into a signal
# ------------------------------------------------------------------
@dataclass
class AnalyticalSignal:
    """A scored, directional signal from the deterministic core."""

    instrument: str
    direction: str  # "long", "short", or "neutral"
    score: float  # bounded in [0, 1]
    confidence: float  # bounded stability proxy, not calibrated probability
    rationale: str

    def is_actionable(
        self,
        score_thr: float = SCORE_THRESHOLD,
        conf_thr: float = CONFIDENCE_THRESHOLD,
    ) -> bool:
        """Return True when the signal clears both thresholds."""
        return (
            self.direction != "neutral"
            and self.score >= score_thr
            and self.confidence >= conf_thr
        )


def score_signal(instrument: str, features: dict[str, float]) -> AnalyticalSignal:
    """Produce a deterministic signal from a feature dictionary.

    The scoring rule combines the momentum z-score and the RSI
    oscillator. The score reflects signal strength, and the direction
    reflects the sign of the momentum. The rule is intentionally
    simple and deterministic, which makes it regression-testable.
    """
    mom_z = features["momentum_z"]
    rsi = features["rsi"]
    vol = features["volatility"]

    if not features.get("data_ready", 0.0):
        return AnalyticalSignal(
            instrument=instrument,
            direction="neutral",
            score=0.0,
            confidence=0.0,
            rationale="insufficient complete candle history",
        )

    # Direction from momentum z-score sign
    if mom_z > 0.5:
        direction = "long"
    elif mom_z < -0.5:
        direction = "short"
    else:
        direction = "neutral"

    # Score from the magnitude of the z-score, capped at 1.0
    raw_score = min(1.0, abs(mom_z) / 2.0)

    # RSI confirmation adjusts the score up or down
    if direction == "long" and rsi > 55:
        raw_score = min(1.0, raw_score * 1.15)
    elif direction == "short" and rsi < 45:
        raw_score = min(1.0, raw_score * 1.15)
    elif direction == "long" and rsi < 45:
        raw_score = raw_score * 0.85
    elif direction == "short" and rsi > 55:
        raw_score = raw_score * 0.85

    score = round(float(np.clip(raw_score, 0.0, 1.0)), 4)

    if direction == "neutral":
        rationale = "momentum z-score within neutral band"
    elif direction == "long":
        rationale = (
            f"positive momentum z={mom_z:.2f} with RSI {rsi:.0f} "
            f"and vol {vol:.3f}"
        )
    else:
        rationale = (
            f"negative momentum z={mom_z:.2f} with RSI {rsi:.0f} "
            f"and vol {vol:.3f}"
        )

    return AnalyticalSignal(
        instrument=instrument,
        direction=direction,
        score=score,
        confidence=0.0,  # set by estimate_confidence
        rationale=rationale,
    )


# ------------------------------------------------------------------
# Confidence field: a stability proxy, separate from score
# ------------------------------------------------------------------
def estimate_confidence(
    instrument: str,
    cache: CandleCache,
    features: dict[str, float],
    lookback: int = LOOKBACK,
) -> float:
    """Estimate a bounded stability proxy across sub-windows.

    This value measures how consistent the signal direction is across
    recent sub-windows of the candle history. A signal that points the
    same way across most sub-windows gets high confidence; a signal
    that flips gets low confidence. This is deliberately separate from
    the score, which measures strength, not consistency. It is not a
    calibrated probability of a profitable outcome.
    """
    candles = cache.get(instrument)
    if "complete" in candles.columns:
        candles = candles.loc[candles["complete"].astype(bool)]
    close = candles["c"]
    n = len(close)
    if n < lookback * 2 or not features.get("data_ready", 0.0):
        return 0.0

    # Compute momentum z-score over multiple sub-windows
    directions: list[int] = []  # +1 for long, -1 for short, 0 for neutral
    step = max(1, lookback // 4)
    for start in range(max(0, n - lookback * 2), n - lookback + 1, step):
        window = close.iloc[start : start + lookback]
        log_ret = np.log(window / window.shift(1)).dropna()
        rolling = log_ret.rolling(lookback // 2).sum().dropna()
        if len(rolling) < 2:
            continue
        rolling_std = float(rolling.std(ddof=1))
        if not np.isfinite(rolling_std) or rolling_std < 1e-12:
            continue
        z = float((rolling.iloc[-1] - rolling.mean()) / rolling_std)
        if z > 0.5:
            directions.append(1)
        elif z < -0.5:
            directions.append(-1)
        else:
            directions.append(0)

    if not directions:
        return 0.5

    # Agreement fraction: how often the sub-window direction matches
    # the primary signal direction from the full lookback
    primary = 1 if features["momentum_z"] > 0.5 else (
        -1 if features["momentum_z"] < -0.5 else 0
    )
    if primary == 0:
        agreement = sum(1 for d in directions if d == 0) / len(directions)
    else:
        matching = sum(1 for d in directions if d == primary)
        agreement = matching / len(directions)

    # Volatility penalty: high volatility reduces confidence
    vol = features["volatility"]
    vol_penalty = float(np.clip(1.0 - vol * 5.0, 0.0, 1.0))

    confidence = float(np.clip(agreement * 0.7 + vol_penalty * 0.3, 0.0, 1.0))
    return round(confidence, 4)


# ------------------------------------------------------------------
# Analytical pipeline: deterministic end-to-end computation
# ------------------------------------------------------------------
@dataclass
class AnalyticalReport:
    """The full deterministic output for one instrument."""

    instrument: str
    features: dict[str, float]
    signal: AnalyticalSignal
    source: str  # "fetch" or "cache"

    def summary(self) -> str:
        """Return a compact one-line summary for display."""
        return (
            f"{self.instrument:<8} dir={self.signal.direction:<7} "
            f"score={self.signal.score:.3f} "
            f"conf={self.signal.confidence:.3f} "
            f"({self.signal.rationale})"
        )


def run_analytical_core(
    instruments: tuple[str, ...] = SYMBOLS,
) -> list[AnalyticalReport]:
    """Run the deterministic analytical core across the universe.

    This is the main entry point. It acquires candles (with caching),
    computes features, scores signals, estimates confidence, and
    returns one report per instrument. No LLM is involved at any
    stage; every output is a deterministic function of the inputs.
    """
    acquisition = DataAcquisition(sketch=True)
    cache = CandleCache(acquisition)

    reports: list[AnalyticalReport] = []
    for inst in instruments:
        candles = cache.get(inst)
        source = cache.source_for(inst)
        features = compute_features(candles)
        signal = score_signal(inst, features)
        signal.confidence = estimate_confidence(inst, cache, features)
        reports.append(
            AnalyticalReport(
                instrument=inst,
                features=features,
                signal=signal,
                source=source,
            )
        )
    return reports


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------
def main() -> None:
    """Run the analytical core and print results for inspection."""
    print("Chapter 26 - Analytical Core (deterministic, sketch mode)")
    print("=" * 64)
    print(f"instruments   : {len(SYMBOLS)}")
    print(f"candles       : {N_CANDLES} per instrument")
    print(f"lookback      : {LOOKBACK} bars")
    print(f"corr window   : {CORR_WINDOW} bars")
    print(f"coint window  : {COINT_WINDOW} bars")
    print()

    # Run the deterministic core
    reports = run_analytical_core()
    print("Signal reports:")
    for r in reports:
        print(f"  {r.summary()}")
    print()

    # Re-run to verify determinism: same inputs, same outputs
    reports2 = run_analytical_core()
    deterministic = all(
        r1.signal.score == r2.signal.score
        and r1.signal.confidence == r2.signal.confidence
        and r1.signal.direction == r2.signal.direction
        for r1, r2 in zip(reports, reports2, strict=True)
    )
    print(f"Determinism check (re-run identical): {deterministic}")
    print()

    # Correlation matrix
    cache = CandleCache(DataAcquisition(sketch=True))
    corr = correlation_matrix(cache)
    print("Correlation matrix (last 60 bars, top-left 4x4):")
    print(corr.iloc[:4, :4].to_string(float_format=lambda v: f"{v:+.3f}"))
    print()

    # Cointegration scan
    results = scan_cointegration(cache)
    coint_pairs = [r for r in results if r.is_cointegrated]
    print(
        f"Cointegration scan: {len(coint_pairs)} candidates after Holm "
        f"correction out of {len(results)} pairs tested"
    )
    for r in coint_pairs[:5]:
        print(f"  {r.summary()}")
    print()

    # Cache statistics
    _ = cache.get("EUR_USD")  # second access is a cache hit
    print(f"Cache stats: {cache.stats()}")
    print()

    print("Deterministic sketch demonstrated:")
    print("  - analytical outputs repeat from versioned inputs")
    print("  - no LLM calls at any stage")
    print("  - score and the stability-based confidence proxy are separate")
    print("  - caching avoids redundant data fetches")


if __name__ == "__main__":
    main()
