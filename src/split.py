"""Reproducible random 80/20 split within each user's deduplicated history."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src.data_loading import REVIEW_COLUMNS, require_columns, require_ids, require_unique


def split_per_user(rev: pd.DataFrame, *, seed: int = config.RANDOM_STATE):
    require_columns(rev, REVIEW_COLUMNS, "Reviews to split")
    require_ids(rev, ("review_id", "user_id", "business_id"), "Reviews to split")
    require_unique(rev, "review_id", "Reviews to split")
    if rev.duplicated(["user_id", "business_id"]).any():
        raise ValueError("Deduplicate reviews by user and business before splitting.")
    train_parts, test_parts = [], []
    for _, history in rev.sort_values("review_id").groupby("user_id"):
        if len(history) < 5:
            train_parts.append(history)
            continue
        train, test = train_test_split(history, test_size=config.TEST_SIZE, random_state=seed)
        train_parts.append(train)
        test_parts.append(test)
    empty = rev.iloc[:0].reset_index(drop=True)
    train = pd.concat(train_parts, ignore_index=True) if train_parts else empty.copy()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else empty.copy()
    return train, test


def main(processed_dir=None):
    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    reviews = pd.read_parquet(processed_dir / "reviews.parquet")
    train, test = split_per_user(reviews)
    train.to_parquet(processed_dir / "train.parquet", index=False)
    test.to_parquet(processed_dir / "test.parquet", index=False)
    print(f"Train: {len(train):,}  Test: {len(test):,}")


if __name__ == "__main__":
    main()
