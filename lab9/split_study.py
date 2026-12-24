from __future__ import annotations

import argparse
import csv
import gzip
import pathlib
import platform
import statistics
import typing

import numpy as np

import river
from lab8.evaluate import (
    MODEL_SEEDS,
    MeanRating,
    Rating,
    make_baseline,
    make_biased_mf,
    predict,
    score,
    split,
)
from river import datasets

TEST_SHARE = 0.2
N_RESAMPLES = 10_000
RESAMPLING_SEED = 42
SCOPES = ("known", "new", "all")


class TimedRating(typing.NamedTuple):
    timestamp: int
    rating: Rating


class Observation(typing.NamedTuple):
    split: str
    case: int
    user: int
    known: bool
    average: float
    baseline: float
    biased_mf: float


def load_timed_ratings() -> list[TimedRating]:
    dataset = datasets.MovieLens100K(unpack_user_and_item=True)
    return [
        TimedRating(x["timestamp"], Rating(ids["user"], ids["item"], y)) for x, y, ids in dataset
    ]


def random_split(ratings: list[TimedRating]) -> tuple[list[TimedRating], list[TimedRating]]:
    return split(ratings, test_share=TEST_SHARE)


def chronological_split(ratings: list[TimedRating]) -> tuple[list[TimedRating], list[TimedRating]]:
    n_train = len(ratings) - round(len(ratings) * TEST_SHARE)
    return ratings[:n_train], ratings[n_train:]


def find_known(train: list[Rating], test: list[Rating]) -> list[bool]:
    users = {rating.user for rating in train}
    films = {rating.item for rating in train}
    return [rating.user in users and rating.item in films for rating in test]


def in_scope(scope: str, known: bool) -> bool:
    return scope == "all" or known == (scope == "known")


def run_split(name: str, train: list[Rating], test: list[Rating]):
    known = find_known(train, test)
    predictions = {
        ("Average rating", ""): predict(MeanRating(), train, test),
        ("Baseline", ""): predict(make_baseline(), train, test),
        **{("BiasedMF", seed): predict(make_biased_mf(seed), train, test) for seed in MODEL_SEEDS},
    }

    scores = []
    for scope in SCOPES:
        chosen = [i for i, is_known in enumerate(known) if in_scope(scope, is_known)]
        cases = [test[i] for i in chosen]
        if not cases:
            continue
        for (model, seed), values in predictions.items():
            result = score(cases, [values[i] for i in chosen])
            scores.append(
                {
                    "split": name,
                    "scope": scope,
                    "model": model,
                    "seed": seed,
                    "cases": len(cases),
                    "users": len({rating.user for rating in cases}),
                    "mae": f"{result['mae']:.4f}",
                    "rmse": f"{result['rmse']:.4f}",
                }
            )

    numbers: dict[typing.Hashable, int] = {}
    observations = []
    for i, rating in enumerate(test):
        errors = {key: abs(rating.value - values[i]) for key, values in predictions.items()}
        observations.append(
            Observation(
                split=name,
                case=i + 1,
                user=numbers.setdefault(rating.user, len(numbers) + 1),
                known=known[i],
                average=errors["Average rating", ""],
                baseline=errors["Baseline", ""],
                biased_mf=statistics.fmean(errors["BiasedMF", seed] for seed in MODEL_SEEDS),
            )
        )
    return scores, observations


def resample_advantage(
    observations: list[Observation], n_resamples: int = N_RESAMPLES, seed: int = RESAMPLING_SEED
) -> tuple[float, np.ndarray]:
    users = {user: i for i, user in enumerate(sorted({o.user for o in observations}))}
    gains, counts = np.zeros(len(users)), np.zeros(len(users))
    for o in observations:
        gains[users[o.user]] += o.baseline - o.biased_mf
        counts[users[o.user]] += 1
    draws = np.random.default_rng(seed).multinomial(
        len(users), np.full(len(users), 1 / len(users)), size=n_resamples
    )
    return float(gains.sum() / counts.sum()), (draws @ gains) / (draws @ counts)


def compare(observations: list[Observation]) -> list[dict[str, typing.Any]]:
    rows = []
    for scope in SCOPES:
        resampled = {}
        for offset, name in enumerate(("random", "chronological")):
            chosen = [o for o in observations if o.split == name and in_scope(scope, o.known)]
            if not chosen:
                continue
            advantage, values = resample_advantage(chosen, seed=RESAMPLING_SEED + offset)
            resampled[name] = (advantage, values)
            rows.append(summarize(scope, name, len(chosen), advantage, values))
        if len(resampled) == 2:
            advantage = resampled["chronological"][0] - resampled["random"][0]
            values = resampled["chronological"][1] - resampled["random"][1]
            rows.append(summarize(scope, "chronological - random", "", advantage, values))
    return rows


def summarize(scope, name, cases, advantage, values) -> dict[str, typing.Any]:
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "scope": scope,
        "split": name,
        "cases": cases,
        "advantage": f"{advantage:.4f}",
        "ci_low": f"{low:.4f}",
        "ci_high": f"{high:.4f}",
    }


def describe(name: str, train: list[TimedRating], test: list[TimedRating]) -> dict[str, typing.Any]:
    train_ratings = [t.rating for t in train]
    test_ratings = [t.rating for t in test]
    train_users = {rating.user for rating in train_ratings}
    train_films = {rating.item for rating in train_ratings}
    latest = max(t.timestamp for t in train)
    return {
        "split": name,
        "train_ratings": len(train),
        "train_users": len(train_users),
        "test_ratings": len(test),
        "test_users": len({rating.user for rating in test_ratings}),
        "test_users_not_in_train": len({r.user for r in test_ratings} - train_users),
        "test_ratings_of_new_users": sum(r.user not in train_users for r in test_ratings),
        "test_ratings_of_new_films": sum(r.item not in train_films for r in test_ratings),
        "test_ratings_known": sum(find_known(train_ratings, test_ratings)),
        "test_ratings_older_than_latest_train": sum(t.timestamp < latest for t in test),
        "test_ratings_same_time_as_latest_train": sum(t.timestamp == latest for t in test),
    }


def write_csv(path: pathlib.Path, rows: list[dict[str, typing.Any]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_observations(path: pathlib.Path, observations: list[Observation]) -> None:
    lines = [",".join(Observation._fields)]
    lines += [
        f"{o.split},{o.case},{o.user},{int(o.known)},"
        f"{o.average:.4f},{o.baseline:.4f},{o.biased_mf:.4f}"
        for o in observations
    ]
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))


def to_markdown(rows: list[dict[str, typing.Any]]) -> str:
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(row[key]) for key in header) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def run_study(ratings: list[TimedRating]):
    ordered = sorted(ratings, key=lambda t: t.timestamp)
    details, scores, observations = [], [], []
    for name, make_split in (("random", random_split), ("chronological", chronological_split)):
        train, test = make_split(ordered)
        details.append(describe(name, train, test))
        split_scores, split_observations = run_split(
            name, [t.rating for t in train], [t.rating for t in test]
        )
        scores += split_scores
        observations += split_observations
    return details, scores, observations, compare(observations)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("lab9-report"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"River {river.__version__} loaded from {pathlib.Path(river.__file__).parent}")
    ratings = load_timed_ratings()
    in_time_order = all(a.timestamp <= b.timestamp for a, b in zip(ratings, ratings[1:]))
    print(f"Dataset file already in time order: {in_time_order}")

    details, scores, observations, comparison = run_study(ratings)
    for name, rows in (("splits", details), ("scores", scores), ("comparison", comparison)):
        write_csv(output / f"{name}.csv", rows)
        print(f"\n## {name}\n\n{to_markdown(rows)}")
    write_observations(output / "observations.csv.gz", observations)


if __name__ == "__main__":
    main()
