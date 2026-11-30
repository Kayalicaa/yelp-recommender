"""STEP 2b - Extract review texts and build one content document per business. [Person A]

Review text is used as a CONTENT feature of the business (dishes, atmosphere, service...).
To avoid data leakage the document is built ONLY from training reviews.
Run:  python -m src.review_text
"""
import json
import pandas as pd
import config

MAX_CHARS = 600      # truncate each review (RAM/speed)
MAX_PER_BIZ = 30     # at most this many training reviews per business


def extract_review_text() -> pd.DataFrame:
    """Read review.json once more and keep the text of the selected review_ids only."""
    ids = set(pd.read_parquet(config.PROCESSED_DIR / "reviews.parquet")["review_id"])
    rows = []
    with open(config.REVIEW_FILE, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["review_id"] in ids:
                rows.append((r["review_id"], r["text"][:MAX_CHARS]))
            if i % 1_000_000 == 0:
                print(f"  lines read: {i:,}  kept: {len(rows):,}")
    return pd.DataFrame(rows, columns=["review_id", "text"])


def build_text_docs(train: pd.DataFrame, review_text: pd.DataFrame) -> pd.Series:
    """business_id -> concatenated text of its training reviews."""
    m = train[["review_id", "business_id"]].merge(review_text, on="review_id")
    m = m.groupby("business_id").head(MAX_PER_BIZ)
    return m.groupby("business_id")["text"].apply(" ".join)


def add_text_to_content(biz: pd.DataFrame, docs: pd.Series) -> pd.DataFrame:
    out = biz.copy()
    out["content"] = out["content"] + " " + out["business_id"].map(docs).fillna("")
    return out


if __name__ == "__main__":
    df = extract_review_text()
    df.to_parquet(config.PROCESSED_DIR / "review_text.parquet")
    print(f"Text saved: {len(df)} reviews")
