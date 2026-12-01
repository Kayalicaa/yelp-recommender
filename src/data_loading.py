"""Read the Yelp JSONL files and retain the target restaurant subset."""
import json

import pandas as pd

import config

BUSINESS_COLUMNS = [
    "business_id", "name", "city", "state", "stars", "review_count", "categories", "attributes",
]
REVIEW_COLUMNS = ["review_id", "user_id", "business_id", "stars", "date"]


def require_columns(table, columns, label):
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}.")


def require_ids(table, columns, label):
    for column in columns:
        valid = table[column].map(lambda value: isinstance(value, str) and bool(value.strip()))
        if not valid.all():
            raise ValueError(f"{label} has missing or invalid {column} values.")


def require_unique(table, column, label):
    if table[column].duplicated().any():
        raise ValueError(f"{label} contains duplicate {column} values.")


def jsonl_records(path, required, ids):
    """Yield objects and report the location of malformed input."""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({exc.msg}).") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")
            missing = sorted(required - record.keys())
            if missing:
                raise ValueError(f"{path}:{line_number}: missing fields: {', '.join(missing)}.")
            for column in ids:
                if not isinstance(record[column], str) or not record[column].strip():
                    raise ValueError(f"{path}:{line_number}: missing or invalid {column}.")
            yield line_number, record


def load_businesses(path=None):
    """Match Restaurants as a comma-delimited category, with an optional state filter."""
    path = path if path is not None else config.BUSINESS_FILE
    rows = []
    for line, record in jsonl_records(path, set(BUSINESS_COLUMNS), ("business_id",)):
        categories = record["categories"]
        if categories is None:
            continue
        if not isinstance(categories, str):
            raise ValueError(f"{path}:{line}: categories must be a string or null.")
        if config.TARGET_CATEGORY not in {category.strip() for category in categories.split(",")}:
            continue
        if config.TARGET_STATE and record["state"] != config.TARGET_STATE:
            continue
        stars = record["stars"]
        if type(stars) not in (int, float) or not 1 <= stars <= 5:
            raise ValueError(f"{path}:{line}: business stars must be a number from 1 to 5.")
        # Serialize attributes because Yelp dictionaries have variable fields and types.
        record["attributes"] = json.dumps(record["attributes"], sort_keys=True)
        rows.append([record[column] for column in BUSINESS_COLUMNS])
    businesses = pd.DataFrame(rows, columns=BUSINESS_COLUMNS)
    require_unique(businesses, "business_id", "Business subset")
    return businesses


def load_reviews(business_ids, path=None):
    """Keep reviews for the catalog. Scan the entire file because histories are unordered."""
    path = path if path is not None else config.REVIEW_FILE
    rows = []
    ids = ("review_id", "user_id", "business_id")
    for line, record in jsonl_records(path, set(REVIEW_COLUMNS), ids):
        if record["business_id"] in business_ids:
            rows.append([record[column] for column in REVIEW_COLUMNS])
        if line % 1_000_000 == 0:
            print(f"  lines read: {line:,}  kept: {len(rows):,}", flush=True)
    reviews = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    # Keep invalid ratings as text until preprocessing can count them. A mixed
    # numeric/string column cannot be written to Parquet as-is.
    reviews["stars"] = reviews["stars"].astype("string")
    reviews["date"] = reviews["date"].astype("string")
    return reviews


def filter_active(reviews, min_user=None, min_business=None):
    """Apply both degree thresholds until no further reviews are removed."""
    min_user = config.MIN_USER_REVIEWS if min_user is None else min_user
    min_business = config.MIN_BUSINESS_REVIEWS if min_business is None else min_business
    require_columns(reviews, ("user_id", "business_id"), "Reviews")
    require_ids(reviews, ("user_id", "business_id"), "Reviews")
    while not reviews.empty:
        users = reviews["user_id"].value_counts()
        businesses = reviews["business_id"].value_counts()
        keep = reviews["user_id"].isin(users[users >= min_user].index)
        keep &= reviews["business_id"].isin(businesses[businesses >= min_business].index)
        if keep.all():
            break
        reviews = reviews.loc[keep]
    return reviews.reset_index(drop=True)


def main(business_file=None, review_file=None, processed_dir=None):
    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    businesses = load_businesses(business_file)
    reviews = load_reviews(set(businesses["business_id"]), review_file)
    processed_dir.mkdir(parents=True, exist_ok=True)
    businesses.to_parquet(processed_dir / "business_raw.parquet", index=False)
    reviews.to_parquet(processed_dir / "reviews_raw.parquet", index=False)
    print(f"Restaurant subset: {len(businesses):,} businesses, {len(reviews):,} reviews.")


if __name__ == "__main__":
    main()
