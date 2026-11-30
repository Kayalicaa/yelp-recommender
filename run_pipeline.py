"""MAIN MODEL: content (category+attributes+city) + review-text TF-IDF + same-city constraint (variant 8).
Saves the model for the GUI and evaluates it on the test set.

Order:  python -m src.data_loading -> python -m src.preprocessing -> python -m src.split
        python -m src.review_text -> python run_pipeline.py -> streamlit run app.py
"""
import json
import joblib
import pandas as pd
import config
from src.review_text import build_text_docs, add_text_to_content
from src.recommender import ContentRecommender
from src.evaluate import evaluate, evaluate_popularity_baseline

biz = pd.read_parquet(config.PROCESSED_DIR / "business.parquet")
train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
review_text = pd.read_parquet(config.PROCESSED_DIR / "review_text.parquet")

# Business content: base content + text of TRAINING reviews only (no leakage)
biz_txt = add_text_to_content(biz, build_text_docs(train, review_text))

model = ContentRecommender(same_city=True, tfidf_kwargs=config.TEXT_TFIDF).fit(biz_txt, train)
joblib.dump(model, config.MODEL_DIR / "recommender.joblib")
print("Model saved.")

results = {"main_model": evaluate(model, test, max_users=10**9),
           "popularity_baseline": evaluate_popularity_baseline(train, test, max_users=10**9)}
for name, r in results.items():
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
(config.MODEL_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
