"""Clean interactions and build the business metadata content field."""
import ast
from functools import lru_cache
import json
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd

import config
from src.data_loading import (
    BUSINESS_COLUMNS, REVIEW_COLUMNS, filter_active, require_columns, require_ids, require_unique,
)

_LEM = WordNetLemmatizer()
PRICE_WORD = {"1": "cheap", "2": "moderate", "3": "pricey", "4": "expensive"}


@lru_cache(maxsize=1)
def text_stopwords():
    try:
        words = stopwords.words("english")
        _LEM.lemmatize("restaurants")
    except LookupError as exc:
        raise RuntimeError(
            "NLTK resources are missing. Run: python -m nltk.downloader stopwords wordnet"
        ) from exc
    return set(words) | {"restaurant", "restaurants", "food"}


def clean_text(text: str) -> str:
    text = re.sub(r"[^a-z\s]", " ", str(text).lower())
    stop = text_stopwords()
    return " ".join(_LEM.lemmatize(token) for token in text.split()
                    if len(token) > 2 and token not in stop)


def attributes_to_text(attributes) -> str:
    if isinstance(attributes, str):
        attributes = json.loads(attributes)
    if not isinstance(attributes, dict):
        return ""
    tokens = []
    for key, value in sorted(attributes.items()):
        if key == "RestaurantsPriceRange2":
            word = PRICE_WORD.get(str(value).strip("'u\" "))
            if word:
                tokens.append(word)
        elif value is True or value == "True":
            tokens.append(key)
        elif isinstance(value, str) and value.startswith("{"):
            try:
                nested = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(nested, dict):
                tokens.extend(key for key, enabled in sorted(nested.items()) if enabled is True)
    return " ".join(tokens)


def build_content(biz: pd.DataFrame) -> pd.DataFrame:
    require_columns(biz, ("business_id", "categories", "attributes", "city"), "Business catalog")
    require_ids(biz, ("business_id",), "Business catalog")
    require_unique(biz, "business_id", "Business catalog")
    biz = biz.copy()
    biz["categories"] = biz["categories"].fillna("").astype("string")
    biz["content"] = (
        biz["categories"].str.replace(",", " ") + " "
        + biz["attributes"].map(attributes_to_text).astype("string") + " "
        + biz["city"].fillna("").astype("string")
    ).map(clean_text)
    return biz.reset_index(drop=True)


def clean_reviews(rev: pd.DataFrame, *, stats=None) -> pd.DataFrame:
    require_columns(rev, REVIEW_COLUMNS, "Reviews")
    require_ids(rev, ("review_id", "user_id", "business_id"), "Reviews")
    scores = pd.to_numeric(rev["stars"], errors="coerce")
    missing = rev["stars"].isna()
    invalid = ~missing & ~scores.isin([1, 2, 3, 4, 5])
    invalid |= rev["stars"].map(lambda value: isinstance(value, bool))
    valid = ~(missing | invalid)
    out = rev.loc[valid].copy()
    out["stars"] = scores.loc[valid].astype("int64")
    out["date"] = pd.to_datetime(out["date"], format="ISO8601", errors="coerce", utc=True)
    if out["date"].isna().any():
        raise ValueError("Reviews with valid ratings must have ISO 8601 dates.")
    # Exact repeats are counted as duplicate interactions. Conflicting uses of a review ID are ambiguous.
    require_unique(out[REVIEW_COLUMNS].drop_duplicates(), "review_id", "Clean reviews")
    deduped = (
        out.sort_values(["date", "review_id"])
        .drop_duplicates(["user_id", "business_id"], keep="last")
        .reset_index(drop=True)
    )
    if stats is not None:
        stats.update(
            missing_stars_in_reviews=int(missing.sum()),
            invalid_stars_in_reviews=int(invalid.sum()),
            duplicate_user_business_reviews_removed=len(out) - len(deduped),
        )
    return deduped


def main(processed_dir=None, *, min_user=None, min_business=None):
    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    min_user = config.MIN_USER_REVIEWS if min_user is None else min_user
    min_business = config.MIN_BUSINESS_REVIEWS if min_business is None else min_business
    biz = pd.read_parquet(processed_dir / "business_raw.parquet")
    rev = pd.read_parquet(processed_dir / "reviews_raw.parquet")
    require_columns(biz, BUSINESS_COLUMNS, "Business subset")
    require_ids(biz, ("business_id",), "Business subset")
    require_unique(biz, "business_id", "Business subset")
    stats = {"businesses_in_restaurant_subset": len(biz), "reviews_in_restaurant_subset": len(rev)}
    cleaned = clean_reviews(rev, stats=stats)
    if not cleaned["business_id"].isin(biz["business_id"]).all():
        raise ValueError("Reviews reference businesses outside the catalog.")
    active = filter_active(cleaned, min_user, min_business)
    biz = build_content(biz.loc[biz["business_id"].isin(active["business_id"])])
    if (
        (active["user_id"].value_counts() < min_user).any()
        or (active["business_id"].value_counts() < min_business).any()
        or set(active["business_id"]) != set(biz["business_id"])
    ):
        raise RuntimeError("The final dataset violates activity thresholds or catalog consistency.")
    stats.update(
        reviews_removed_by_activity_filter=len(cleaned) - len(active),
        reviews_after_filter=len(active),
        businesses_after_filter=len(biz),
    )
    biz.to_parquet(processed_dir / "business.parquet", index=False)
    active.to_parquet(processed_dir / "reviews.parquet", index=False)
    (processed_dir / "data_quality.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
