from __future__ import annotations

import csv
import gzip

import numpy as np
import pytest

from lab8.evaluate import Rating
from lab9.split_study import (
    Observation,
    TimedRating,
    chronological_split,
    compare,
    describe,
    find_known,
    random_split,
    resample_advantage,
    run_study,
    write_observations,
)

RATINGS = [
    TimedRating(10 * u + i, Rating(f"user {u}", f"film {i}", float(1 + (u * i + u) % 5)))
    for u in range(20)
    for i in range(10)
]


@pytest.mark.parametrize("make_split", [random_split, chronological_split])
def test_splits_have_the_same_sizes_and_use_every_rating_once(make_split):
    train, test = make_split(RATINGS)
    assert (len(train), len(test)) == (160, 40)
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(RATINGS)


def test_chronological_split_never_trains_on_later_ratings():
    train, test = chronological_split(RATINGS)
    assert max(t.timestamp for t in train) < min(t.timestamp for t in test)
    assert describe("chronological", train, test)["test_ratings_older_than_latest_train"] == 0


def test_random_split_mixes_older_and_later_ratings():
    train, test = random_split(RATINGS)
    assert describe("random", train, test)["test_ratings_older_than_latest_train"] > 0


def test_a_case_is_known_only_if_user_and_film_are_in_train():
    train = [Rating("a", "x", 3.0), Rating("b", "y", 4.0)]
    test = [Rating("a", "y", 1.0), Rating("a", "z", 1.0), Rating("c", "x", 1.0)]
    assert find_known(train, test) == [True, False, False]


def make_observations(name, advantages):
    return [
        Observation(name, i + 1, i + 1, True, 1.0, 1.0, 1.0 - gain)
        for i, gain in enumerate(advantages)
    ]


def test_advantage_is_positive_when_biased_mf_has_the_smaller_error():
    advantage, values = resample_advantage(make_observations("random", [0.1, 0.3]), 100)
    assert advantage == pytest.approx(0.2)
    assert values.shape == (100,)
    assert np.all((values >= 0.1 - 1e-9) & (values <= 0.3 + 1e-9))


def test_resampling_keeps_all_ratings_of_a_user_together():
    observations = [Observation("random", i, 1, True, 1.0, 1.0, 1.0 - i / 10) for i in range(5)]
    advantage, values = resample_advantage(observations, 50)
    assert values == pytest.approx(np.full(50, advantage))


def test_comparison_reports_the_difference_between_the_splits():
    observations = make_observations("random", [0.1] * 5)
    observations += make_observations("chronological", [0.3] * 5)
    rows = {(row["scope"], row["split"]): row for row in compare(observations)}
    assert rows["known", "random"]["advantage"] == "0.1000"
    assert rows["known", "chronological"]["advantage"] == "0.3000"
    assert rows["known", "chronological - random"]["advantage"] == "0.2000"


def test_scores_and_observations_agree():
    details, scores, observations, _ = run_study(RATINGS[::-1])
    assert [row["split"] for row in details] == ["random", "chronological"]
    for row in scores:
        if row["scope"] == "all" and row["model"] == "Baseline":
            errors = [o.baseline for o in observations if o.split == row["split"]]
            assert float(row["mae"]) == pytest.approx(np.mean(errors), abs=1e-4)


def test_observations_file_contains_no_ratings_or_films(tmp_path):
    path = tmp_path / "observations.csv.gz"
    write_observations(path, make_observations("random", [0.1, 0.3]))
    with gzip.open(path, "rt") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == ["split", "case", "user", "known", "average", "baseline", "biased_mf"]
    assert rows[1]["biased_mf"] == "0.7000"
