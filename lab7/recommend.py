from __future__ import annotations

import csv
import pathlib

from river import optim, reco

Rating = tuple[str, str, float]

RATINGS_PATH = pathlib.Path(__file__).parent / "ratings.csv"


def load_ratings(path: pathlib.Path = RATINGS_PATH) -> list[Rating]:
    with path.open(newline="") as file:
        return [(row["user"], row["item"], float(row["rating"])) for row in csv.DictReader(file)]


def train(ratings: list[Rating], n_epochs: int = 50, seed: int = 42) -> reco.BiasedMF:
    model = reco.BiasedMF(
        n_factors=5,
        bias_optimizer=optim.SGD(0.05),
        latent_optimizer=optim.SGD(0.05),
        latent_initializer=optim.initializers.Normal(mu=0.0, sigma=0.1, seed=seed),
    )
    for _ in range(n_epochs):
        for user, item, rating in ratings:
            model.learn_one(user=user, item=item, y=rating)
    return model


def recommend(model: reco.base.Ranker, user: str, ratings: list[Rating], k: int = 3) -> list[str]:
    items = {item for _, item, _ in ratings}
    already_rated = {item for rater, item, _ in ratings if rater == user}
    return model.rank(user, items - already_rated)[:k]
