"""The AI Engineering Stack.
Chapter 26 - Building the Analytical Core.

Pytest module that guards the analytical core's process-stable
determinism guarantee. The synthetic candle generator must produce
the same output across Python processes, which requires a
deterministic instrument-to-seed mapping rather than the built-in
``hash`` function (randomized per process via ``PYTHONHASHSEED``).
The tests pin the mapping, pin representative candle values, and
verify the full core is reproducible across repeated runs.

Run from the project root:

    python -m pytest code/chapters/test_ch26_analytical_core.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

# Make the sibling module importable when collected from the
# project root without installing a package.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import (  # noqa: E402
    CandleCache,
    DataAcquisition,
    INSUFFICIENT_DATA_DEFAULTS,
    INSTRUMENT_SEED_OFFSETS,
    RNG_SEED,
    SYMBOLS,
    _instrument_seed_offset,
    compute_features,
    run_analytical_core,
    scan_cointegration,
    score_signal,
    synthetic_candles,
)


# ------------------------------------------------------------------
# Deterministic instrument-to-seed mapping
# ------------------------------------------------------------------
class TestInstrumentSeedMapping:
    """The seed mapping must be explicit and process-stable."""

    @pytest.mark.parametrize(
        "instrument,offset",
        [
            ("EUR_USD", 0),
            ("GBP_USD", 1),
            ("USD_JPY", 2),
            ("AUD_USD", 3),
            ("USD_CAD", 4),
            ("EUR_GBP", 5),
            ("EUR_JPY", 6),
            ("GBP_JPY", 7),
            ("XAU_USD", 8),
        ],
    )
    def test_canonical_offset_is_explicit(self, instrument, offset):
        assert INSTRUMENT_SEED_OFFSETS[instrument] == offset
        assert _instrument_seed_offset(instrument) == offset

    def test_every_canonical_symbol_has_an_offset(self):
        for inst in SYMBOLS:
            assert inst in INSTRUMENT_SEED_OFFSETS

    def test_canonical_offsets_are_distinct(self):
        offsets = list(INSTRUMENT_SEED_OFFSETS.values())
        assert len(offsets) == len(set(offsets))

    def test_ad_hoc_offset_is_stable_across_calls(self):
        # An ad hoc instrument must return the same offset on every
        # call within a process, and the value must not depend on the
        # built-in hash function.
        first = _instrument_seed_offset("ZZZ_USD")
        second = _instrument_seed_offset("ZZZ_USD")
        assert first == second

    def test_ad_hoc_offset_is_nonnegative_and_bounded(self):
        offset = _instrument_seed_offset("ZZZ_USD")
        assert 0 <= offset < 10000


# ------------------------------------------------------------------
# Cross-process stability of synthetic candles
# ------------------------------------------------------------------
class TestSyntheticCandleStability:
    """Synthetic candles must be reproducible across Python processes.

    The pinned close values below are committed to the repository. If
    the generator regresses to a hash-based seed, the pinned values
    would differ under a different ``PYTHONHASHSEED`` and the test
    would fail in CI, which is the cross-process stability guarantee.
    """

    @pytest.mark.parametrize(
        "instrument,first_close,last_close",
        [
            ("EUR_USD", 1.080660, 1.067754),
            ("GBP_USD", 1.273605, 1.205469),
            ("USD_JPY", 150.169926, 168.980373),
            ("AUD_USD", 0.658207, 0.612909),
            ("USD_CAD", 1.356252, 1.273185),
            ("EUR_GBP", 0.855048, 0.844610),
            ("EUR_JPY", 162.851849, 174.055592),
            ("GBP_JPY", 191.108214, 211.388700),
            ("XAU_USD", 2046.586771, 2090.620355),
        ],
    )
    def test_pinned_close_values(self, instrument, first_close, last_close):
        candles = synthetic_candles(instrument)
        assert candles["c"].iloc[0] == pytest.approx(first_close, abs=1e-6)
        assert candles["c"].iloc[-1] == pytest.approx(last_close, abs=1e-6)

    def test_repeated_calls_produce_identical_candles(self):
        a = synthetic_candles("EUR_USD")
        b = synthetic_candles("EUR_USD")
        assert np.allclose(a["c"].values, b["c"].values)

    def test_seed_argument_changes_the_path(self):
        a = synthetic_candles("EUR_USD", seed=RNG_SEED)
        b = synthetic_candles("EUR_USD", seed=RNG_SEED + 100)
        assert not np.allclose(a["c"].values, b["c"].values)


# ------------------------------------------------------------------
# Full core determinism
# ------------------------------------------------------------------
class TestCoreDeterminism:
    """The full analytical core must be reproducible across runs."""

    def test_two_runs_match(self):
        first = run_analytical_core()
        second = run_analytical_core()
        assert len(first) == len(second)
        for r1, r2 in zip(first, second, strict=True):
            assert r1.instrument == r2.instrument
            assert r1.signal.direction == r2.signal.direction
            assert r1.signal.score == r2.signal.score
            assert r1.signal.confidence == r2.signal.confidence


# ------------------------------------------------------------------
# Insufficient-data handling in compute_features
# ------------------------------------------------------------------
class TestInsufficientDataDefaults:
    """compute_features must return deterministic defaults for
    empty or too-short candle input instead of crashing or
    propagating NaN values through the feature dictionary.
    """

    @staticmethod
    def _frame(rows):
        """Build a candle DataFrame from a list of (o, h, l, c) rows."""
        import pandas as pd

        cols = ["o", "h", "l", "c"]
        return pd.DataFrame(rows, columns=cols)

    def test_empty_frame_returns_defaults(self):
        feats = compute_features(self._frame([]))
        assert feats == dict(INSUFFICIENT_DATA_DEFAULTS)

    def test_empty_frame_does_not_crash(self):
        # Regression guard: indexing the last close on an empty
        # series previously raised IndexError.
        feats = compute_features(self._frame([]))
        assert feats["last_close"] == 0.0
        assert feats["momentum"] == 0.0
        assert feats["volatility"] == 0.0

    def test_single_row_returns_defaults_with_real_close(self):
        feats = compute_features(self._frame([(1.0, 1.1, 0.9, 1.05)]))
        assert feats["last_close"] == pytest.approx(1.05)
        # Log returns need two rows, so derived features fall back.
        assert feats["momentum"] == 0.0
        assert feats["volatility"] == 0.0
        assert feats["momentum_z"] == 0.0
        assert feats["rsi"] == 50.0
        assert feats["range_fraction"] == 0.0

    def test_two_rows_have_no_nan(self):
        # Two rows produce a single log return, so std(ddof=1) is
        # NaN; the guard must collapse it to 0.0 rather than
        # propagate NaN into the signal scorer.
        feats = compute_features(
            self._frame([(1.0, 1.1, 0.9, 1.05), (1.05, 1.1, 0.95, 1.08)])
        )
        for key, value in feats.items():
            assert not np.isnan(value), f"{key} is NaN"
        assert feats["last_close"] == pytest.approx(1.08)
        assert feats["volatility"] == 0.0

    def test_empty_features_produce_neutral_signal(self):
        feats = compute_features(self._frame([]))
        sig = score_signal("TEST_USD", feats)
        assert sig.direction == "neutral"
        assert not np.isnan(sig.score)
        assert not np.isnan(sig.confidence)

    def test_defaults_are_deterministic_across_calls(self):
        empty = self._frame([])
        first = compute_features(empty)
        second = compute_features(empty)
        assert first == second
        assert first == dict(INSUFFICIENT_DATA_DEFAULTS)

    def test_normal_candles_still_produce_features(self):
        # The guard must not change behavior for healthy input.
        candles = synthetic_candles("EUR_USD")
        feats = compute_features(candles)
        assert feats["last_close"] > 0.0
        assert feats["volatility"] > 0.0
        for value in feats.values():
            assert not np.isnan(value)

    def test_incomplete_last_candle_is_excluded(self):
        candles = synthetic_candles("EUR_USD")
        complete_features = compute_features(candles)
        candles.loc[candles.index[-1], "complete"] = False
        filtered_features = compute_features(candles)
        expected = compute_features(candles.iloc[:-1])
        assert filtered_features == expected
        assert filtered_features != complete_features


class TestCacheAndCointegrationBoundaries:
    """Cache isolation and pair-scan multiplicity are explicit."""

    def test_cache_returns_defensive_copies(self):
        cache = CandleCache(DataAcquisition(sketch=True))
        first = cache.get("EUR_USD")
        original = float(first.iloc[0]["c"])
        first.iloc[0, first.columns.get_loc("c")] = 999.0
        second = cache.get("EUR_USD")
        assert float(second.iloc[0]["c"]) == pytest.approx(original)
        assert cache.stats()["hits"] == 1
        assert cache.stats()["misses"] == 1

    def test_pair_scan_uses_adjusted_p_values(self):
        cache = CandleCache(DataAcquisition(sketch=True))
        results = scan_cointegration(cache, SYMBOLS[:4])
        assert len(results) == 6
        assert all(result.adjusted_p_value >= result.p_value for result in results)
        assert all(
            not result.is_cointegrated or result.adjusted_p_value <= 0.05
            for result in results
        )
