import numpy as np
import pytest

import calibration_power as c


def test_file_contract():
    model = c.CLEAN[0]
    cfg = c.config.MODELS[model]
    group = {
        k: {"params": {"size": v}, "wrapper_version": "w1"}
        for k, v in zip("xyz", [3, 4, 5])
    }

    def record(i):
        return {
            "model": model,
            "item_file": "dev",
            "sample": 0,
            "prompt_version": "canonical",
            "wrapper_version": "w1",
            "item_id": i,
            "max_new_tokens": 1024,
            "hf_id": cfg["hf_id"],
            "revision": cfg.get("revision"),
        }

    rows = list(map(record, "xyz"))
    assert c.validate_records(rows, model, "dev", group) == rows[:2]
    with pytest.raises(ValueError, match="incomplete"):
        c.validate_records(rows[:1], model, "dev", group)
    with pytest.raises(ValueError, match="duplicate"):
        c.validate_records(rows + [rows[0]], model, "dev", group)
    for key, wrong in [
        ("model", c.EXPOSED),
        ("revision", "bad"),
        ("sample", 1),
        ("max_new_tokens", 4096),
        ("prompt_version", "native"),
    ]:
        with pytest.raises(ValueError, match="mismatched"):
            c.validate_records(
                [dict(rows[0], **{key: wrong}), rows[1]], model, "dev", group
            )


def test_total_ability_and_free_response_curve():
    target = np.array([1, 0, 1, 1, 1, 1, 0, 1])
    b = np.array([1.5, 2.5, -1, -0.5])
    free = {"b_free": np.repeat(b, 2)}
    model = {"b_pred": np.repeat(b, 2), "resid_var": 0}
    rates, t1, t2 = c.at_ability(target, free, model)
    assert t1 == pytest.approx(t2)
    assert np.allclose(rates["model"], rates["rasch"])
    assert rates["model"].mean() == pytest.approx(target.mean())
    assert c.gaps(rates)["model_all"] < 0
    assert c.at_ability(target[::-1], free, model)[1] == pytest.approx(t1)
    with pytest.raises(ValueError, match="finite ability"):
        c.at_ability(np.zeros(8), free, model)


def test_residual_direction_and_size_weighting():
    pred = np.array([0.4, 0.2, 0.6, 0.4])
    obs = np.array([0.6, 0.2, 0.4, 0.4])
    d = c.gaps({"observed": obs, "model": pred, "rasch": pred})
    assert d["observed_all"] == pytest.approx(0)
    assert d["model_all"] == pytest.approx(-20)
    assert d["model_residual_3"] == pytest.approx(40)
    assert d["model_residual_4"] == pytest.approx(0)
    assert d["model_residual_all"] == pytest.approx(20)


def test_clean_fit_independent_of_target_and_all_half_splits():
    rng = np.random.default_rng(298)
    n = 80
    x = c.design(n)
    theta = np.linspace(-1, 1, 6)[:, None]
    assert np.linalg.matrix_rank(x) == 4
    p = c.irt._sigmoid(theta - x @ np.array([1, 0.7, 0.6, -0.2]))
    y = (rng.random(p.shape) < p).astype(int)
    target = (rng.random(4 * n) < 0.5).astype(int)
    first, _, free, model = c.analyze(y, target)
    second, _, free2, model2 = c.analyze(y, 1 - target)
    assert np.allclose(free["b_free"], free2["b_free"])
    assert np.allclose(model["eta"], model2["eta"])
    assert first["observed_all"] == pytest.approx(-second["observed_all"])
    leave, splits = c.stability(y, target, free)
    assert set(leave.omitted) == set(c.CLEAN)
    assert splits["first"].nunique() == 10
    assert np.isfinite(splits.free_r).all()


def test_paired_bootstrap_indices():
    idx = c.stratified_indices(20, np.random.default_rng(5))
    assert np.array_equal(idx // 20, np.repeat(np.arange(4), 20))
    assert len(set(idx)) < len(idx)
    assert np.array_equal(idx, c.stratified_indices(20, np.random.default_rng(5)))
