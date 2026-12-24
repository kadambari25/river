from __future__ import annotations

import pytest

from lab7.recommend import load_ratings, recommend, train

RATINGS = load_ratings()
USERS = sorted({user for user, _, _ in RATINGS})


@pytest.fixture(scope="module")
def model():
    return train(RATINGS)


def test_top_films_for_bob(model):
    assert recommend(model, "Bob", RATINGS) == ["Alien", "Harry Potter", "Love Actually"]


@pytest.mark.parametrize("user", USERS)
def test_rated_films_are_never_recommended(model, user):
    rated = {item for rater, item, _ in RATINGS if rater == user}
    assert rated.isdisjoint(recommend(model, user, RATINGS, k=10))


def test_nothing_is_recommended_when_every_film_is_rated(model):
    films = {item for _, item, _ in RATINGS}
    ratings = RATINGS + [("Grace", film, 7.0) for film in films]
    assert recommend(model, "Grace", ratings) == []
