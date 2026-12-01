import json

import pandas as pd
import pytest

from src import data_loading, preprocessing, review_text
from src.data_loading import BUSINESS_COLUMNS, REVIEW_COLUMNS
from src.split import split_per_user


def test_jsonl_category_membership_and_input_errors(tmp_path):
    path = tmp_path / "business.json"
    base = dict(name="Place", city=None, state="PA", stars=4.5, review_count=6, attributes={})
    rows = [
        {**base, "business_id": "a", "categories": "Mexican, Restaurants , Tacos"},
        {**base, "business_id": "b", "categories": "Food, NonRestaurants"},
        {**base, "business_id": "c", "categories": "Restaurants", "state": "CA"},
    ]
    raw = "\n".join(map(json.dumps, rows))
    path.write_text(raw, encoding="utf-8")
    assert data_loading.load_businesses(path)["business_id"].tolist() == ["a"]
    path.write_text(raw + "\n{bad JSON\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"business\.json:4: invalid JSON"):
        data_loading.load_businesses(path)

    path = tmp_path / "reviews.json"
    review = dict(review_id="r", user_id="", business_id="a", stars=5, date="2024-01-01")
    path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid user_id"):
        data_loading.load_reviews({"a"}, path)
    del review["stars"]
    path.write_text(json.dumps(review), encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields: stars"):
        data_loading.load_reviews({"a"}, path)


def test_raw_mixed_ratings_are_counted_after_loading(tmp_path):
    business_file = tmp_path / "business.json"
    review_file = tmp_path / "reviews.json"
    business = dict(
        name="Place", city="City", state="PA", stars=4.5, review_count=6, attributes={},
        business_id="a", categories="Restaurants, Thai",
    )
    business_file.write_text(json.dumps(business), encoding="utf-8")
    raw = [
        dict(review_id=f"r{i}", user_id=f"u{i}", business_id="a", stars=stars, date="2024-01-01")
        for i, stars in enumerate([None, "bad rating", True, 5])
    ]
    review_file.write_text("\n".join(map(json.dumps, raw)), encoding="utf-8")
    data_loading.main(business_file, review_file, tmp_path)
    preprocessing.main(tmp_path, min_user=1, min_business=1)
    reviews = pd.read_parquet(tmp_path / "reviews.parquet")
    assert reviews["stars"].tolist() == [5]
    stats = json.loads((tmp_path / "data_quality.json").read_text())
    assert stats["missing_stars_in_reviews"] == 1
    assert stats["invalid_stars_in_reviews"] == 2


def test_cleaning_precedes_activity_filter_and_counts_removals(tmp_path):
    rev = pd.DataFrame([
        ("1", "u1", "a", 2, "2024-01-01"),
        ("2", "u1", "a", 3, "2024-02-01"),
        ("3", "u1", "a", 5, "2024-02-01"),
        ("4", "u1", "b", 5, "2024-01-01"),
        ("5", "u2", "a", 4, "2024-01-01"),
        ("6", "u2", "b", 5, "2024-01-01"),
        ("7", "u3", "c", 4, "2024-01-01"),
        ("8", "u3", "d", 4, "2024-01-01"),
        ("9", "u4", "c", 5, "2024-01-01"),
        ("10", "u4", "d", None, "2024-01-01"),
        ("11", "u5", "d", 9, "2024-01-01"),
    ], columns=REVIEW_COLUMNS)
    biz = pd.DataFrame(
        [(item, item, "City", "PA", 4.0, 100, "Restaurants, Thai", "null") for item in "abcd"],
        columns=BUSINESS_COLUMNS,
    )
    rev.sample(frac=1, random_state=42).to_parquet(tmp_path / "reviews_raw.parquet")
    biz.to_parquet(tmp_path / "business_raw.parquet")
    preprocessing.main(tmp_path, min_user=2, min_business=2)
    clean = pd.read_parquet(tmp_path / "reviews.parquet")
    assert set(clean["review_id"]) == {"3", "4", "5", "6"}
    assert set(clean["business_id"]) == set(pd.read_parquet(tmp_path / "business.parquet")["business_id"])
    assert clean["user_id"].value_counts().min() == clean["business_id"].value_counts().min() == 2
    stats = json.loads((tmp_path / "data_quality.json").read_text())
    assert stats["missing_stars_in_reviews"] == 1
    assert stats["invalid_stars_in_reviews"] == 1
    assert stats["duplicate_user_business_reviews_removed"] == 2
    assert stats["reviews_removed_by_activity_filter"] == 3


def test_split_is_disjoint_repeatable_and_keeps_empty_schema():
    reviews = pd.DataFrame([
        (f"{user}-{index}", user, f"item-{index}", 5, "2024-01-01")
        for user, count in (("short", 4), ("long", 10))
        for index in range(count)
    ], columns=REVIEW_COLUMNS)
    empty = reviews.iloc[:0]
    for result in split_per_user(empty):
        pd.testing.assert_frame_equal(result, empty)
    short = reviews[reviews["user_id"] == "short"]
    train, test = split_per_user(short)
    pd.testing.assert_frame_equal(train, short)
    pd.testing.assert_frame_equal(test, empty)

    train, test = split_per_user(reviews)
    assert len(test) == 2
    assert set(test["user_id"]) == {"long"}
    assert set(train["review_id"]).isdisjoint(test["review_id"])
    assert len(train) + len(test) == len(reviews)
    repeated = split_per_user(reviews.iloc[::-1])
    pd.testing.assert_frame_equal(train, repeated[0])
    pd.testing.assert_frame_equal(test, repeated[1])
    with pytest.raises(ValueError, match="duplicate review_id"):
        split_per_user(pd.concat([reviews, reviews]))


def test_text_join_is_unique_deterministic_and_training_only(monkeypatch):
    monkeypatch.setattr(review_text, "MAX_PER_BIZ", 2)
    train = pd.DataFrame(
        [("r3", "a"), ("r2", "a"), ("r1", "a")], columns=["review_id", "business_id"]
    )
    texts = pd.DataFrame([
        ("r1", "first"), ("r1", "first"), ("r2", "second"),
        ("r3", "third"), ("heldout", "excluded"),
    ], columns=["review_id", "text"])
    docs = review_text.build_text_docs(train, texts)
    assert docs.to_dict() == {"a": "first second"}
    pd.testing.assert_series_equal(docs, review_text.build_text_docs(train.iloc[::-1], texts))

    conflicting = texts.copy()
    conflicting.loc[0, "text"] = "different"
    with pytest.raises(ValueError, match="conflicting text"):
        review_text.build_text_docs(train, conflicting)
    with pytest.raises(ValueError, match="Missing or empty text for 1 training reviews"):
        review_text.build_text_docs(train, texts[texts["review_id"] != "r3"])
