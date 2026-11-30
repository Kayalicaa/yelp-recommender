"""Central settings. Every module reads from here so the whole team uses the same parameters."""
from pathlib import Path

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"          # JSON files downloaded from Kaggle go here
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "data" / "model"
for d in (RAW_DIR, PROCESSED_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

BUSINESS_FILE = RAW_DIR / "yelp_academic_dataset_business.json"
REVIEW_FILE = RAW_DIR / "yelp_academic_dataset_review.json"

# --- Subset (the full data is very large: ~7M reviews) ---
TARGET_CATEGORY = "Restaurants"   # only businesses in this category
TARGET_STATE = "PA"               # single state to save RAM (None = all states, very large)
MIN_USER_REVIEWS = 20             # users with at least this many reviews
MIN_BUSINESS_REVIEWS = 10         # businesses with at least this many reviews

# --- Model ---
RANDOM_STATE = 42
TEST_SIZE = 0.20                  # 80% / 20% split
LIKE_THRESHOLD = 4.0              # >= 4 stars = "liked"
TOP_N = 5                         # project guide: exactly 5 recommendations
TFIDF_MAX_FEATURES = 5000

# Review-text TF-IDF settings (main model and experiments share the same settings)
TEXT_TFIDF = dict(max_features=20000, stop_words="english", sublinear_tf=True, min_df=5, max_df=0.5)
