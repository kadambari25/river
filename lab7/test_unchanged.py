from __future__ import annotations

import pytest

from lab7.recommend import load_ratings, recommend, train

RATINGS = load_ratings()
FILMS = {item for _, item, _ in RATINGS}
USERS = sorted({user for user, _, _ in RATINGS})


@pytest.fixture(scope="module")
def model():
    return train(RATINGS)


def test_predicted_ratings_for_bob(model):
    expected = {
        "Terminator": 8.99,
        "Superman": 8.00,
        "Star Wars": 7.00,
        "Alien": 6.86,
        "Harry Potter": 5.01,
        "Love Actually": 4.24,
        "Notting Hill": 2.00,
    }
    predicted = {film: model.predict_one("Bob", film) for film in FILMS}
    assert predicted == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("user", USERS)
def test_films_are_ordered_by_predicted_rating(model, user):
    predicted = [model.predict_one(user, film) for film in recommend(model, user, RATINGS)]
    assert predicted == sorted(predicted, reverse=True)


@pytest.mark.parametrize("user", USERS)
def test_films_are_known_unique_and_limited_to_k(model, user):
    films = recommend(model, user, RATINGS, k=3)
    assert 0 < len(films) <= 3
    assert len(films) == len(set(films))
    assert set(films) <= FILMS


def test_new_user_receives_the_same_films(model):
    assert recommend(model, "Frank", RATINGS) == ["Star Wars", "Superman", "Harry Potter"]
