"""Run the full pipeline on small, reproducibly generated synthetic Yelp-shaped JSONL files."""
import json

import joblib
import pandas as pd

import config
from experiment import SELECTION_FILE, default_selection, variant_specs, write_json
import run_pipeline
from src import data_loading, preprocessing, review_text, split

DEMO_DIR = config.ROOT / "data" / "demo"
DEMO_ACTIVITY = {"min_user": 5, "min_business": 2}
DEMO_TFIDF = {**config.TEXT_TFIDF, "min_df": 1, "max_df": 1.0}
CITIES = ("Philadelphia", "Pittsburgh")
CUISINES = ("Italian", "Mexican", "Indian", "Thai", "Bakery", "Mediterranean")
DISHES = ("pasta", "tacos", "curry", "noodles", "pastries", "falafel")


def write_fixture(directory):
    directory.mkdir(parents=True, exist_ok=True)
    business_file = directory / config.BUSINESS_FILE.name
    review_file = directory / config.REVIEW_FILE.name
    with business_file.open("w", encoding="utf-8") as stream:
        for i in range(12):
            j = i % len(CUISINES)
            business = {
                "business_id": f"demo-business-{i:02}",
                "name": f"{CUISINES[j]} Kitchen {i + 1}",
                "city": CITIES[i // len(CUISINES)],
                "state": "PA",
                "stars": 4.5,
                "review_count": 8,
                "categories": f"Restaurants, {CUISINES[j]}",
                "attributes": {"OutdoorSeating": "True", "RestaurantsPriceRange2": "2"},
            }
            stream.write(json.dumps(business) + "\n")
    with review_file.open("w", encoding="utf-8") as stream:
        for user in range(12):
            for offset in range(8):
                i = (user + offset) % 12
                review = {
                    "review_id": f"demo-review-{user:02}-{offset:02}",
                    "business_id": f"demo-business-{i:02}",
                    "user_id": f"demo-user-{user:02}",
                    "date": f"2024-01-{offset + 1:02} 12:00:00",
                    "stars": 3 if offset in (0, 6) else 4 + offset % 2,
                    "text": f"The {DISHES[i % len(DISHES)]} were fresh. Friendly service and outdoor seating.",
                }
                stream.write(json.dumps(review) + "\n")
    return business_file, review_file


def main(directory=DEMO_DIR):
    processed_dir = directory / "processed"
    model_dir = directory / "model"
    business_file, review_file = write_fixture(directory / "raw")
    data_loading.main(business_file, review_file, processed_dir)
    preprocessing.main(processed_dir, **DEMO_ACTIVITY)
    split.main(processed_dir)
    review_text.main(review_file, processed_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    selection = default_selection(variant_specs(DEMO_TFIDF), "synthetic_default")
    write_json(model_dir / SELECTION_FILE, selection)
    model = run_pipeline.main(processed_dir=processed_dir, model_dir=model_dir)
    reloaded = joblib.load(model_dir / "recommender.joblib")
    user = "demo-user-00"
    expected = model.recommend(user)
    if expected.empty:
        raise RuntimeError(f"Synthetic demo produced no recommendations for {user}.")
    pd.testing.assert_frame_equal(expected, reloaded.recommend(user))
    print(f"Verified reloaded model: {len(expected)} recommendations for {user}.")
    return reloaded


if __name__ == "__main__":
    main()
