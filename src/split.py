"""STEP 3 - Train/test split. [Person B]

Per-user 80%/20% split: 20% of each user's reviews go to the test set,
so every test user also has a history in the training set.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
import config


def split_per_user(rev: pd.DataFrame):
    train_parts, test_parts = [], []
    for _, g in rev.groupby("user_id"):
        if len(g) < 5:                       # users with very few reviews stay in train only
            train_parts.append(g)
            continue
        tr, te = train_test_split(g, test_size=config.TEST_SIZE,
                                  random_state=config.RANDOM_STATE)
        train_parts.append(tr)
        test_parts.append(te)
    return pd.concat(train_parts), pd.concat(test_parts)


if __name__ == "__main__":
    rev = pd.read_parquet(config.PROCESSED_DIR / "reviews.parquet")
    train, test = split_per_user(rev)
    train.to_parquet(config.PROCESSED_DIR / "train.parquet")
    test.to_parquet(config.PROCESSED_DIR / "test.parquet")
    print(f"Train: {len(train)}  Test: {len(test)}")
