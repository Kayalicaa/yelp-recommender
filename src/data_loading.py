"""STEP 1 - Data loading and subset selection. [Person A]"""
import json
import pandas as pd
import config


def load_businesses() -> pd.DataFrame:
    """business.json (JSON lines) -> DataFrame, target category/state only."""
    df = pd.read_json(config.BUSINESS_FILE, lines=True)
    df = df[df["categories"].notna()]
    df = df[df["categories"].str.contains(config.TARGET_CATEGORY, na=False)]
    if config.TARGET_STATE:
        df = df[df["state"] == config.TARGET_STATE]
    return df[["business_id", "name", "city", "state", "stars",
               "review_count", "categories", "attributes"]].reset_index(drop=True)


def load_reviews(business_ids: set) -> pd.DataFrame:
    """Read the WHOLE review.json line by line and keep only the selected businesses.
    (The file is not sorted by user; stopping early would break user histories.)"""
    rows = []
    with open(config.REVIEW_FILE, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["business_id"] in business_ids:
                rows.append((r["review_id"], r["user_id"], r["business_id"],
                             r["stars"], r["date"]))
            if i % 1_000_000 == 0:
                print(f"  lines read: {i:,}  kept: {len(rows):,}")
    return pd.DataFrame(rows, columns=["review_id", "user_id", "business_id", "stars", "date"])


def filter_active(reviews: pd.DataFrame) -> pd.DataFrame:
    """Active user/business filter; repeated until the result no longer changes."""
    while True:
        n0 = len(reviews)
        u = reviews["user_id"].value_counts()
        reviews = reviews[reviews["user_id"].isin(u[u >= config.MIN_USER_REVIEWS].index)]
        b = reviews["business_id"].value_counts()
        reviews = reviews[reviews["business_id"].isin(b[b >= config.MIN_BUSINESS_REVIEWS].index)]
        if len(reviews) == n0:
            break
    return reviews.reset_index(drop=True)


if __name__ == "__main__":
    biz = load_businesses()
    print(f"Target businesses (before filtering): {len(biz)}")
    rev = filter_active(load_reviews(set(biz.business_id)))
    biz = biz[biz.business_id.isin(rev.business_id)].reset_index(drop=True)
    biz.to_parquet(config.PROCESSED_DIR / "business_raw.parquet")
    rev.to_parquet(config.PROCESSED_DIR / "reviews_raw.parquet")
    print(f"Businesses: {len(biz)}  Reviews: {len(rev)}  Users: {rev.user_id.nunique()}")
