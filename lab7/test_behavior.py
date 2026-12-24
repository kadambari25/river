from __future__ import annotations

from lab7.recommend import load_ratings, recommend, train


def test_top_films_for_bob():
    ratings = load_ratings()
    assert recommend(train(ratings), "Bob", ratings) == ["Terminator", "Superman", "Star Wars"]
