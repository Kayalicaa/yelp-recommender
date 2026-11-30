"""STEP 2 - Preprocessing and building the business content field. [Person A]"""
import re
import ast
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import config

for pkg in ("stopwords", "wordnet"):
    nltk.download(pkg, quiet=True)
_STOP = set(stopwords.words("english")) | {"restaurant", "restaurants", "food"}  # present almost everywhere, not discriminative
_LEM = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """lowercase -> remove punctuation -> tokenize -> remove stopwords -> lemmatize"""
    text = re.sub(r"[^a-z\s]", " ", str(text).lower())
    tokens = [_LEM.lemmatize(t) for t in text.split() if t not in _STOP and len(t) > 2]
    return " ".join(tokens)


PRICE_WORD = {"1": "cheap", "2": "moderate", "3": "pricey", "4": "expensive"}


def attributes_to_text(attr) -> str:
    """Turn the attributes dictionary into meaningful text tokens.
    - attributes whose value is 'True' are added (e.g. OutdoorSeating -> 'outdoorseating')
    - the price level becomes a word (RestaurantsPriceRange2: '2' -> 'moderate')
    - nested dictionaries (Ambience, GoodForMeal...) arrive as strings; they are parsed and the True keys are added
    """
    if not isinstance(attr, dict):
        return ""
    tokens = []
    for k, v in attr.items():
        if v is None:
            continue
        if k == "RestaurantsPriceRange2":
            w = PRICE_WORD.get(str(v).strip("'u\" "))
            if w:
                tokens.append(w)
        elif str(v) == "True":
            tokens.append(k)
        elif isinstance(v, str) and v.startswith("{"):
            try:
                inner = ast.literal_eval(v)
                tokens += [ik for ik, iv in inner.items() if iv is True]
            except (ValueError, SyntaxError):
                pass
    return " ".join(tokens)


def build_content(biz: pd.DataFrame) -> pd.DataFrame:
    biz = biz.drop_duplicates("business_id").copy()
    biz["categories"] = biz["categories"].fillna("")
    biz["content"] = (
        biz["categories"].str.replace(",", " ") + " "
        + biz["attributes"].apply(attributes_to_text) + " "
        + biz["city"].fillna("")
    ).apply(clean_text)
    return biz.reset_index(drop=True)


def clean_reviews(rev: pd.DataFrame) -> pd.DataFrame:
    rev = rev.drop_duplicates(["user_id", "business_id"]).dropna(subset=["stars"])
    return rev.reset_index(drop=True)


if __name__ == "__main__":
    biz = pd.read_parquet(config.PROCESSED_DIR / "business_raw.parquet")
    rev = pd.read_parquet(config.PROCESSED_DIR / "reviews_raw.parquet")
    build_content(biz).to_parquet(config.PROCESSED_DIR / "business.parquet")
    clean_reviews(rev).to_parquet(config.PROCESSED_DIR / "reviews.parquet")
    print("Preprocessing done.")
