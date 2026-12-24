from __future__ import annotations

import argparse
import json
import pathlib
import platform
import random
import statistics
import typing

import river
from river import datasets, metrics, optim, preprocessing, reco, stats

LOWEST_RATING = 1.0
HIGHEST_RATING = 5.0
SPLIT_SEED = 42
MODEL_SEEDS = (1, 2, 3, 4, 5)


class Rating(typing.NamedTuple):
    user: str
    item: str
    value: float


class MeanRating(reco.base.Ranker):
    def __init__(self):
        super().__init__()
        self.mean = stats.Mean()

    def learn_one(self, user, item, y, x=None):
        self.mean.update(y)

    def predict_one(self, user, item, x=None):
        return self.mean.get()


def load_ratings() -> list[Rating]:
    dataset = datasets.MovieLens100K(unpack_user_and_item=True)
    return [Rating(ids["user"], ids["item"], y) for _, y, ids in dataset]


def split(
    ratings: list[Rating], test_share: float = 0.2, seed: int = SPLIT_SEED
) -> tuple[list[Rating], list[Rating]]:
    n_test = round(len(ratings) * test_share)
    held_out = set(random.Random(seed).sample(range(len(ratings)), n_test))
    train = [rating for i, rating in enumerate(ratings) if i not in held_out]
    test = [rating for i, rating in enumerate(ratings) if i in held_out]
    return train, test


def make_baseline() -> reco.Baseline:
    return reco.Baseline(optimizer=optim.SGD(0.025), l2=0.0)


def make_biased_mf(seed: int) -> reco.BiasedMF:
    return reco.BiasedMF(
        n_factors=10,
        bias_optimizer=optim.SGD(0.025),
        latent_optimizer=optim.SGD(0.05),
        latent_initializer=optim.initializers.Normal(mu=0.0, sigma=0.1, seed=seed),
        l2_bias=0.0,
        l2_latent=0.0,
    )


def predict(model: reco.base.Ranker, train: list[Rating], test: list[Rating]) -> list[float]:
    clipped = preprocessing.PredClipper(model, y_min=LOWEST_RATING, y_max=HIGHEST_RATING)
    for rating in train:
        clipped.learn_one({}, rating.value, user=rating.user, item=rating.item)
    return [float(clipped.predict_one({}, user=rating.user, item=rating.item)) for rating in test]


def score(test: list[Rating], predictions: list[float]) -> dict[str, float]:
    mae, rmse = metrics.MAE(), metrics.RMSE()
    for rating, prediction in zip(test, predictions, strict=True):
        mae.update(rating.value, prediction)
        rmse.update(rating.value, prediction)
    return {"cases": len(test), "mae": mae.get(), "rmse": rmse.get()}


def score_by_rating(test: list[Rating], predictions: list[float]) -> dict[int, dict[str, float]]:
    groups = {}
    for value in sorted({rating.value for rating in test}):
        selected = [p for rating, p in zip(test, predictions, strict=True) if rating.value == value]
        groups[int(value)] = {
            "cases": len(selected),
            "mean_prediction": statistics.fmean(selected),
            "mae": statistics.fmean(abs(value - p) for p in selected),
        }
    return groups


def evaluate(ratings: list[Rating]) -> dict[str, typing.Any]:
    train, test = split(ratings)
    pairs = {(rating.user, rating.item) for rating in train}
    if any((rating.user, rating.item) in pairs for rating in test):
        raise ValueError("A user-film pair appears in both the training and the test ratings")

    known_users = {rating.user for rating in train}
    known_items = {rating.item for rating in train}
    mean = predict(MeanRating(), train, test)
    baseline = predict(make_baseline(), train, test)
    biased_mf = {seed: predict(make_biased_mf(seed), train, test) for seed in MODEL_SEEDS}
    main = biased_mf[MODEL_SEEDS[0]]

    return {
        "data": {
            "ratings": len(ratings),
            "users": len({rating.user for rating in ratings}),
            "films": len({rating.item for rating in ratings}),
            "train": len(train),
            "test": len(test),
            "test_users": len({rating.user for rating in test}),
            "test_films": len({rating.item for rating in test}),
            "test_ratings_of_unknown_users": sum(r.user not in known_users for r in test),
            "test_ratings_of_unknown_films": sum(r.item not in known_items for r in test),
        },
        "models": {
            "Average rating": score(test, mean),
            "Baseline": score(test, baseline),
            "BiasedMF": score(test, main),
        },
        "biased_mf_by_seed": {seed: score(test, p) for seed, p in biased_mf.items()},
        "biased_mf_closer_than_baseline": sum(
            abs(r.value - a) < abs(r.value - b)
            for r, a, b in zip(test, main, baseline, strict=True)
        ),
        "biased_mf_by_real_rating": score_by_rating(test, main),
        "baseline_by_real_rating": score_by_rating(test, baseline),
    }


def to_markdown(results: dict[str, typing.Any]) -> str:
    lines = ["## Data", "", "| Item | Count |", "|---|---:|"]
    lines += [f"| {name.replace('_', ' ')} | {n:,} |" for name, n in results["data"].items()]
    lines += ["", "## Results on the held-out ratings", ""]
    lines += ["| Model | Cases | MAE | RMSE |", "|---|---:|---:|---:|"]
    lines += [
        f"| {name} | {s['cases']:,} | {s['mae']:.4f} | {s['rmse']:.4f} |"
        for name, s in results["models"].items()
    ]
    lines += ["", "## BiasedMF with different random starting values", ""]
    lines += ["| Seed | MAE | RMSE |", "|---:|---:|---:|"]
    lines += [
        f"| {seed} | {s['mae']:.4f} | {s['rmse']:.4f} |"
        for seed, s in results["biased_mf_by_seed"].items()
    ]
    closer = results["biased_mf_closer_than_baseline"]
    share = closer / results["data"]["test"]
    lines += ["", f"BiasedMF is closer to the real rating in {closer:,} cases ({share:.1%})."]
    for name, key in (
        ("BiasedMF", "biased_mf_by_real_rating"),
        ("Baseline", "baseline_by_real_rating"),
    ):
        lines += ["", f"## {name} by real rating", ""]
        lines += ["| Real rating | Cases | Mean prediction | MAE |", "|---:|---:|---:|---:|"]
        lines += [
            f"| {value} | {s['cases']:,} | {s['mean_prediction']:.2f} | {s['mae']:.4f} |"
            for value, s in results[key].items()
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("lab8-report"))
    output = parser.parse_args().output

    print(f"Python {platform.python_version()}")
    print(f"River {river.__version__} loaded from {pathlib.Path(river.__file__).parent}")
    results = evaluate(load_ratings())
    report = to_markdown(results)
    print(report)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.md").write_text(report)
    (output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
