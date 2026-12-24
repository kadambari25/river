from __future__ import annotations

import math

import pytest

from lab8.evaluate import (
    MeanRating,
    Rating,
    evaluate,
    make_baseline,
    make_biased_mf,
    predict,
    score,
    score_by_rating,
    split,
)

RATINGS = [
    Rating(f"user {u}", f"film {i}", float(1 + (u * i + u) % 5))
    for u in range(20)
    for i in range(10)
]


def test_split_uses_every_rating_exactly_once():
    train, test = split(RATINGS)
    assert len(train) == 160
    assert len(test) == 40
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(RATINGS)


def test_split_is_reproducible_and_depends_on_the_seed():
    assert split(RATINGS, seed=1) == split(RATINGS, seed=1)
    assert split(RATINGS, seed=1) != split(RATINGS, seed=2)


def test_scores_match_a_calculation_by_hand():
    test = [Rating("a", "x", 5.0), Rating("a", "y", 3.0), Rating("b", "x", 1.0)]
    result = score(test, [4.0, 3.0, 3.0])
    assert result["cases"] == 3
    assert result["mae"] == pytest.approx(1.0)
    assert result["rmse"] == pytest.approx(math.sqrt(5 / 3))


def test_scores_by_real_rating():
    test = [Rating("a", "x", 5.0), Rating("a", "y", 1.0), Rating("b", "x", 1.0)]
    result = score_by_rating(test, [4.0, 2.0, 4.0])
    assert result[1] == {"cases": 2, "mean_prediction": 3.0, "mae": 2.0}
    assert result[5] == {"cases": 1, "mean_prediction": 4.0, "mae": 1.0}


def test_mean_rating_ignores_user_and_film():
    train = [Rating("a", "x", 2.0), Rating("b", "y", 4.0)]
    test = [Rating("a", "y", 1.0), Rating("c", "z", 5.0)]
    assert predict(MeanRating(), train, test) == [3.0, 3.0]


@pytest.mark.parametrize("model", [make_baseline(), make_biased_mf(seed=1)])
def test_predictions_stay_between_1_and_5(model):
    train, test = split(RATINGS)
    assert all(1.0 <= p <= 5.0 for p in predict(model, train, test))


def test_a_pair_in_both_parts_is_rejected():
    with pytest.raises(ValueError, match="both the training and the test"):
        evaluate([Rating("a", "x", 3.0)] * 10)
