"""Shared dataset and model defaults."""
import os
from pathlib import Path

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "data" / "model"


def model_dir():
    """Allow Streamlit and the training commands to load a separate model."""
    return Path(os.environ.get("YELP_MODEL_DIR") or MODEL_DIR)


BUSINESS_FILE = RAW_DIR / "yelp_academic_dataset_business.json"
REVIEW_FILE = RAW_DIR / "yelp_academic_dataset_review.json"

TARGET_CATEGORY = "Restaurants"
TARGET_STATE = "PA"
MIN_USER_REVIEWS = 20
MIN_BUSINESS_REVIEWS = 10

RANDOM_STATE = 42
TEST_SIZE = 0.20
LIKE_THRESHOLD = 4.0
TOP_N = 5
TFIDF_MAX_FEATURES = 5000
TEXT_TFIDF = dict(max_features=20000, stop_words="english", sublinear_tf=True, min_df=5, max_df=0.5)
