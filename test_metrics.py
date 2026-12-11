"""
Unit tests for app/evaluation/metrics.py.

Tests use only NumPy – no network or database required.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.evaluation.metrics import l2_relative_error, mae, rmse


class TestL2RelativeError:
    def test_perfect_prediction_is_zero(self):
        arr = np.array([1.0, 2.0, 3.0])
        assert l2_relative_error(arr, arr) == pytest.approx(0.0)

    def test_known_value(self):
        pred = np.array([1.0, 0.0])
        ref = np.array([1.0, 1.0])
        # ||pred - ref|| = 1.0, ||ref|| = sqrt(2)
        expected = 1.0 / np.sqrt(2)
        assert l2_relative_error(pred, ref) == pytest.approx(expected, rel=1e-6)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            l2_relative_error(np.ones(3), np.ones(4))

    def test_zero_reference_returns_inf(self):
        result = l2_relative_error(np.ones(3), np.zeros(3))
        assert result == float("inf")


class TestRMSE:
    def test_perfect_prediction_is_zero(self):
        arr = np.array([1.0, 2.0, 3.0])
        assert rmse(arr, arr) == pytest.approx(0.0)

    def test_known_value(self):
        pred = np.array([0.0, 0.0])
        ref = np.array([1.0, 1.0])
        # sqrt(mean([1, 1])) = 1.0
        assert rmse(pred, ref) == pytest.approx(1.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            rmse(np.ones(3), np.ones(5))


class TestMAE:
    def test_perfect_prediction_is_zero(self):
        arr = np.array([1.0, 2.0, 3.0])
        assert mae(arr, arr) == pytest.approx(0.0)

    def test_known_value(self):
        pred = np.array([1.0, 3.0])
        ref = np.array([2.0, 2.0])
        # mean(|1-2|, |3-2|) = mean(1, 1) = 1.0
        assert mae(pred, ref) == pytest.approx(1.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            mae(np.ones(2), np.ones(3))
