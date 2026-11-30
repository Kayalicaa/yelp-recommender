"""Compares model variants (for the ablation table in the report). Run: python experiment.py val | final"""
import sys
import pandas as pd
import config
from src.preprocessing import clean_text
from src.recommender import ContentRecommender
from src.review_text import build_text_docs, add_text_to_content
from src.evaluate import evaluate, evaluate_popularity_baseline


TEXT_TFIDF = config.TEXT_TFIDF


def run(biz, train, test, review_text=None, max_users=500, only=None):
    cat_only = biz["categories"].fillna("").str.replace(",", " ").apply(clean_text)
    biz_cat = biz.assign(content=cat_only)
    variants = [  # (name, business table, model parameters)
        ("1) content (category+attributes+city)", biz, {}),
        ("2) category only", biz_cat, {}),
        ("3) content + same city", biz, {"same_city": True}),
        ("4) category only + same city", biz_cat, {"same_city": True}),
        ("5) category + city + popularity 0.1", biz_cat, {"same_city": True, "pop_weight": 0.1}),
        ("6) category + city + popularity 0.3", biz_cat, {"same_city": True, "pop_weight": 0.3}),
    ]
    if review_text is not None:   # review-text variants (built from training reviews only)
        biz_txt = add_text_to_content(biz, build_text_docs(train, review_text))
        variants += [
            ("7) content + review text", biz_txt, {"tfidf_kwargs": TEXT_TFIDF}),
            ("8) content + review text + same city", biz_txt,
             {"tfidf_kwargs": TEXT_TFIDF, "same_city": True}),
            ("9) review text + city + popularity 0.3 (hybrid)", biz_txt,
             {"tfidf_kwargs": TEXT_TFIDF, "same_city": True, "pop_weight": 0.3}),
        ]
    if only:   # only the listed variant numbers (e.g. ["1", "3", "8", "9"])
        variants = [v for v in variants if v[0].split(")")[0] in only]
    rows = []
    for name, b, kw in variants:
        m = ContentRecommender(**kw).fit(b, train)
        r = evaluate(m, test, max_users=max_users)
        rows.append({"model": name, **r})
        print(name, {k: round(v, 4) for k, v in r.items() if k != "users_evaluated"}, flush=True)
    r = evaluate_popularity_baseline(train, test, max_users=max_users)
    rows.append({"model": "baseline: top-5 popular", **r})
    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    # STEP A (model selection, does NOT touch the test set):  python experiment.py val
    # STEP B (final result, test set, all users):             python experiment.py final
    mode = sys.argv[1] if len(sys.argv) > 1 else "val"
    biz = pd.read_parquet(config.PROCESSED_DIR / "business.parquet")
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    rt_path = config.PROCESSED_DIR / "review_text.parquet"
    rt = pd.read_parquet(rt_path) if rt_path.exists() else None
    if mode == "val":
        from src.split import split_per_user
        train_sub, val = split_per_user(train)      # split the training set again 80%/20%
        df = run(biz, train_sub, val, rt, max_users=1000)
        out = "experiment_validation.csv"
    else:
        df = run(biz, train, test, rt, max_users=10**9, only=["1", "3", "8", "9"])
        out = "final_test_results.csv"
    df.to_csv(config.MODEL_DIR / out, index=False)
    print("\n", df.round(4).to_string(index=False))
