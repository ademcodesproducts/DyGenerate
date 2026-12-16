import numpy as np
import pandas as pd
import pytest

import adaptive as a


def test_map_extremes_and_mask():
    y = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    b = np.zeros_like(y)
    theta = a.ability(y, b)
    assert theta[1] > 0 and theta[0] == pytest.approx(-theta[1])
    assert np.allclose(theta, (y - a.prob(theta[:, None] - b)).sum(1))
    assert np.allclose(a.ability(y, b, False), 0)
    assert np.allclose(
        a.ability(y, b, np.array([False, True, True])), a.ability(y[:, 1:], b[:, 1:])
    )


def test_no_peeking_or_replacement():
    rng = np.random.default_rng(4)
    b = np.linspace(-2, 2, 120)
    region = np.repeat(np.arange(4), 30)
    y = rng.integers(0, 2, (3, len(b)))
    tie = rng.random(y.shape)
    idx = a.choose(y, b, region, tie, "adaptive", 20)
    for i, row in enumerate(idx):
        assert len(set(row)) == 20 and set(region[row[:4]]) == set(range(4))
        unseen = y.copy()
        unseen[i] = 1 - y[i]
        unseen[i, row[:8]] = y[i, row[:8]]
        assert np.array_equal(
            a.choose(unseen, b, region, tie, "adaptive", 9)[i], row[:9]
        )
    with pytest.raises(ValueError, match="too few"):
        a.choose(y, b, region, tie, "range", 31)
    assert np.all(region[a.choose(y, b, region, tie, "range", 30)] == 0)


def test_disjoint_split():
    frame = pd.DataFrame(
        {
            "zone": np.repeat(range(4), 50),
            "generator": np.repeat(["h", "a"], 100),
            "size": np.tile(np.repeat([3, 5], 50), 2),
            "level": 0,
        }
    )
    part = a.split(frame, np.random.default_rng(4))
    assert all(part[:50] == "test")
    assert [(part == s).sum() for s in ("fit", "gold", "test")] == [30, 60, 110]


def test_ties_reversals_and_change():
    x = np.array([0.0, 1.0, 2.0])
    m = a.rank_metrics(-x, x, np.array([True, False, True]))
    assert m["tau"] == -1 and m["reversal"] == 1 and m["pairs"] == 2
    assert np.isnan(a.rank_metrics(x * 0, x, np.zeros(3, bool))["tau"])
    assert np.isnan(a.rank_metrics(x, x, np.zeros(3, bool))["reversal"])
    result = a.metrics(x / 2, x, x, np.array([[0, 1]]), np.ones(3, bool))
    assert result["pred_change_error_pp"] == -50 and result["raw_mae_pp"] == 0


def test_screen_shared_prefix_and_known_region():
    rng = np.random.default_rng(42)
    r = np.repeat(np.arange(4), 100)
    y = np.array([r == 0], float)
    b = np.zeros(len(r))
    limits = dict.fromkeys(a.BUDGETS, 3)
    rows = {
        (m, k): rest
        for m, k, *rest in a.replay(y, b, r, b, rng.random(y.shape), limits)
    }
    assert len(rows) == 25
    plain, screen = rows["adaptive", 100], rows["screen", 100]
    assert screen[3][0] and screen[0][0] < plain[0][0]
    assert screen[1][0] == plain[1][0]
    assert rows["range", 100][1][0] == 1
