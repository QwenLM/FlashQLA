import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "tools"))
sys.path.insert(0, str(_ROOT))

import autocp.fit as autocp_fit  # noqa: E402


def test_nonnegative_lstsq_rejects_negative_intercept():
    x = np.arange(1.0, 4.0)
    X = np.column_stack([x, np.zeros(3), np.ones(3)])
    y = np.array([0.1, 0.4, 0.9])

    raw, *_ = np.linalg.lstsq(X, y, rcond=None)
    assert raw[2] < 0

    coef = autocp_fit._nonnegative_lstsq(X, y)
    assert np.all(coef >= 0)
    assert coef[0] == pytest.approx(3.6 / 14)
    assert coef[1] == 0 and coef[2] == 0


def test_nonnegative_lstsq_recovers_nonnegative_solution():
    X = np.column_stack([np.arange(1.0, 4.0), np.array([0.0, 1.0, 0.0]), np.ones(3)])
    y = 2.0 * X[:, 0] + X[:, 1] + 1.0
    coef = autocp_fit._nonnegative_lstsq(X, y)
    np.testing.assert_allclose(coef, [2.0, 1.0, 1.0], atol=1e-12)


def test_nonnegative_lstsq_never_returns_negative_coefficients():
    rng = np.random.default_rng(0)
    for _ in range(50):
        X = rng.normal(size=(20, 3))
        y = rng.normal(size=20)
        assert np.all(autocp_fit._nonnegative_lstsq(X, y) >= 0)
