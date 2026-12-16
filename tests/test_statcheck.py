import numpy as np
import pandas as pd
import pytest

import statcheck as s


@pytest.fixture
def panel():
    rows = []
    for gen in ("tinyzero", "reasoning_gym"):
        for size in range(3, 7):
            for j in range(size):
                for m, role in (("a", "exposed"), ("b", "parent")):
                    for sample in range(2 if j == 0 else 1):
                        correct = int(gen == "tinyzero" and j == 0 and sample == 0)
                        rows.append(dict(task="countdown", prompt_version="canonical",
                                         generator=gen, size=size, level=0, model=m, role=role,
                                         item_id=f"{gen}-{size}-{j}", sample=sample,
                                         wrapper_version="w1", correct=correct))
    return pd.DataFrame(rows)


def test_direction_and_weight(panel):
    # Larger cell must not receive more weight, nor the item with two samples.
    expected = (0.5/3 + 0.5/4)/2
    assert s.home_advantage(panel, "countdown", "canonical")["a"] == pytest.approx(expected)
    panel.loc[panel.model == "b", "correct"] = 0
    assert s.did(panel, "countdown", "canonical")["a", "b"] == pytest.approx(expected)


def test_pairing(panel):
    result = s.bootstrap_paired(panel.sample(frac=1, random_state=42), 300, 2)
    assert np.std(result["countdown", "canonical", "ha", "a", ""]) > 0
    assert np.all(result["countdown", "canonical", "did", "a", "b"] == 0)


def test_gold(panel):
    stats, _ = s._statistics(panel, "countdown", "canonical", 10, 1)
    assert stats["gold", "a", ""][0] == pytest.approx((.5/5 + .5/6)/6)


def test_bad_input(panel):
    with pytest.raises(ValueError, match="duplicate"):
        s.bootstrap_paired(pd.concat([panel, panel]))
    with pytest.raises(ValueError, match="unmatched"):
        s.bootstrap_paired(panel.iloc[:-1])


def test_sparse():
    assert s.flags(.001, .029, .002, .025) == (True, True)
    assert s.flags(-.01, -1e-18, -.03, .03) == (False, True)
    assert s.zero_upper(50) == pytest.approx(.05815508)
    assert s.floor_simulation(10, 30)[0] == (0, 0, 1)


@pytest.mark.parametrize("old,new,check", [
    ("x[indices].mean(axis=1)", "np.column_stack([x[rng.choice(len(x), indices.shape), j].mean(1) for j in range(x.shape[1])])", test_pairing),
    ("groups[\"G1\" if inside else \"G2\"].append(draws)",
     "groups[\"G1\" if inside else \"G2\"].extend([draws]*size)", test_direction_and_weight),
    ('estimates["G1"] - estimates.pop("away_B")',
     'estimates.pop("away_B") - estimates["G1"]', test_direction_and_weight),
])
def test_mutations(panel, monkeypatch, old, new, check):
    import inspect
    src = inspect.getsource(s._statistics)
    assert src.count(old) == 1
    scope = vars(s).copy()
    exec(src.replace(old, new), scope)
    monkeypatch.setattr(s, "_statistics", scope["_statistics"])
    with pytest.raises(AssertionError):
        check(panel)

