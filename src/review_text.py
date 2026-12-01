"""Extract selected review text and create documents from the current training split."""
import pandas as pd

import config
from src.data_loading import jsonl_records, require_columns, require_ids, require_unique

MAX_CHARS = 600
MAX_PER_BIZ = 30


def deduplicate_text(review_text):
    require_columns(review_text, ("review_id", "text"), "Review text")
    require_ids(review_text, ("review_id",), "Review text")
    unique = review_text[["review_id", "text"]].drop_duplicates()
    require_unique(unique, "review_id", "Review text (conflicting text for the same review ID)")
    return unique


def extract_review_text(review_file=None, processed_dir=None):
    review_file = config.REVIEW_FILE if review_file is None else review_file
    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    reviews = pd.read_parquet(processed_dir / "reviews.parquet")
    require_columns(reviews, ("review_id",), "Clean reviews")
    require_ids(reviews, ("review_id",), "Clean reviews")
    ids = set(reviews["review_id"])
    rows = []
    for line, record in jsonl_records(review_file, {"review_id"}, ("review_id",)):
        if record["review_id"] in ids:
            review = record.get("text")
            if not isinstance(review, str) or not review[:MAX_CHARS].strip():
                raise ValueError(f"{review_file}:{line}: selected review has missing or empty text.")
            rows.append((record["review_id"], review[:MAX_CHARS]))
        if line % 1_000_000 == 0:
            print(f"  lines read: {line:,}  kept: {len(rows):,}", flush=True)
    if ids - {review_id for review_id, _ in rows}:
        raise ValueError("Some cleaned review IDs are absent from the raw review file.")
    return deduplicate_text(pd.DataFrame(rows, columns=["review_id", "text"]))


def build_text_docs(train: pd.DataFrame, review_text: pd.DataFrame) -> pd.Series:
    """Select up to 30 training reviews per business in ascending review ID order."""
    require_columns(train, ("review_id", "business_id"), "Training reviews")
    require_ids(train, ("review_id", "business_id"), "Training reviews")
    require_unique(train, "review_id", "Training reviews")
    require_columns(review_text, ("review_id", "text"), "Review text")
    text = deduplicate_text(review_text.loc[review_text["review_id"].isin(train["review_id"])])
    merged = train[["review_id", "business_id"]].merge(
        text, on="review_id", how="left", validate="one_to_one"
    )
    valid = merged["text"].map(lambda value: isinstance(value, str) and bool(value.strip()))
    if not valid.all():
        count = int((~valid).sum())
        raise ValueError(
            f"Missing or empty text for {count} training reviews. Rerun python -m src.review_text."
        )
    selected = merged.sort_values("review_id").groupby("business_id").head(MAX_PER_BIZ)
    return selected.groupby("business_id")["text"].agg(" ".join)


def add_text_to_content(biz: pd.DataFrame, docs: pd.Series) -> pd.DataFrame:
    return biz.assign(content=biz["content"] + " " + biz["business_id"].map(docs).fillna(""))


def main(review_file=None, processed_dir=None):
    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    texts = extract_review_text(review_file, processed_dir)
    texts.to_parquet(processed_dir / "review_text.parquet", index=False)
    print(f"Text saved: {len(texts):,} reviews")


if __name__ == "__main__":
    main()
