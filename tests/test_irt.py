import json

import numpy as np
import pandas as pd
import pytest

import calibrate
import irt


def test_matrix():
    rows = [("a", "parent", 0, 1), ("a", "parent", 1, 0),
            ("b", "exposed", 0, 1), ("c", "exposed_checkpoint", 0, 1)]
    d = pd.DataFrame(rows, columns=["model", "role", "sample", "correct"])
    d = d.assign(task="countdown", prompt_version="canonical", generator="tinyzero",
                 size=3, level=0, item_id="i", wrapper_version="w1")
    y, w, meta = irt.build_response_matrix(d, "countdown", "canonical")
    assert list(y.index) == ["a"] and y.at["a", "i"] == .5 and w.at["a", "i"] == 2
    assert meta.at["i", "generator"] == "tinyzero"
    assert len(irt.build_response_matrix(d, "countdown", "canonical", ())[0]) == 3


def test_brute_rasch():
    # Identical rows force theta=0 by symmetry. Optimize b on a dense grid.
    y = np.array([[0, 1, .5]]*2)
    fit = irt.fit_rasch(y, np.full_like(y, 2))
    b = np.linspace(-6, 6, 12001)
    for j, hits in enumerate([0, 4, 2]):
        loss = hits*b + 4*np.logaddexp(0, -b) + b*b/18
        assert abs(b[np.argmin(loss)] - fit["b_free"][j]) < .0006
    np.testing.assert_allclose(fit["theta"], 0, atol=1e-8)
    assert fit["extreme_items"].tolist() == [True, True, False]
    assert fit["converged"] and np.isfinite(fit["b_free_se"]).all()


def test_brute_lltm():
    # Identical models. Independent integral on a normal density grid, no Hermite rule.
    y = np.array([[0., 0., 1.]]*2)
    fit = irt.fit_lltm(y, np.ones_like(y), np.ones((3, 1)), nodes=41)
    u = np.linspace(-8, 8, 401)
    density = np.exp(-u**2/2)
    density /= density.sum()
    b = np.arange(-1, 3, .02)[:, None]
    best = []
    for tau in np.arange(0, 4, .02):
        p = 1/(1+np.exp(b+tau*u))
        ll = 2*np.log(((1-p)**2)@density) + np.log((p**2)@density)
        ll -= (b[:, 0]**2 + tau**2)/18
        best.append((ll.max(), b[ll.argmax(), 0], tau))
    _, intercept, scale = max(best)
    assert fit["converged"]
    assert abs(fit["eta"][0]-intercept) < .02
    assert abs(np.sqrt(fit["resid_var"])-scale) < .02


def test_identification():
    with pytest.raises(ValueError, match="disconnected"):
        irt.fit_rasch(np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="aliased"):
        irt.fit_lltm(np.eye(2), np.ones((2, 2)), np.ones((2, 2)))
    assert irt.item_information(3, 3) == .25


def test_extreme_and_missing():
    y = np.array([[1., 1., np.nan], [0., 0., 0.]])
    w = np.isfinite(y).astype(int)
    for result in (irt.fit_rasch(y, w), irt.fit_lltm(y, w, np.ones((3, 1)))):
        assert result["extreme_models"].all()
        assert result["extreme_items"].tolist() == [False, False, True]
        assert abs(sum(result["theta"])) < 1e-9


def test_study(tmp_path):
    assert calibrate.coverage_range(20) == [17, 20]
    result = calibrate.simulate(31000, 0, 0)
    assert result["systematic"] > .95 and result["converged"]
    assert result == calibrate.simulate(31000, 0, 0)


def test_pilot_outputs(tmp_path):
    rows, items = [], {}
    for g in ["tinyzero", "reasoning_gym"]:
        for size in range(3, 7):
            key = g+str(size)
            items[key] = dict(generator=g, task="countdown", params=dict(size=size, level=0))
            for m in range(2):
                rows.append(dict(generator=g, size=size, level=0, task="countdown",
                                 correct=int(size <= 4+m), sample=0, item_id=key,
                                 wrapper_version="w1", model=str(m), role="base",
                                 prompt_version="canonical"))
    def run():
        calibrate.pilot_fit(pd.DataFrame(rows), items, "countdown", "canonical", tmp_path)
        return {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    first = run()
    assert len(first) == 4 and first == run()
    assert "underpowered" in json.loads(first["fit_summary.json"])["gate_b"]
