from __future__ import annotations

import pathlib
import platform

import river
from lab7.recommend import load_ratings, recommend, train


def main() -> None:
    ratings = load_ratings()
    model = train(ratings)
    print(f"Python {platform.python_version()}")
    print(f"River {river.__version__} loaded from {pathlib.Path(river.__file__).parent}")
    for user in ("Bob", "Frank"):
        rated = {item for rater, item, _ in ratings if rater == user}
        print(f"\nTop 3 films for {user}, who has rated {len(rated)} films")
        for position, item in enumerate(recommend(model, user, ratings), start=1):
            status = "already rated" if item in rated else "not rated yet"
            print(f"{position}. {item:<14} {model.predict_one(user, item):5.2f}  {status}")


if __name__ == "__main__":
    main()
