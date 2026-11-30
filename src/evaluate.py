"""STEP 5 - Evaluation: Precision@5, Recall@5, MAP@5. [Person B]

Definition of relevant: businesses the user rated >= 4 stars in the TEST set.
Note: low scores are expected because only content similarity is used;
interpret this in the report (Discussion). Comparing with a baseline (5 most popular businesses) is useful.
"""
import numpy as np
import pandas as pd
import config
from src.recommender import ContentRecommender


def precision_recall_ap(recommended: list, relevant: set, k: int = config.TOP_N):
    hits, ap = 0, 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            ap += hits / rank
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    ap = ap / min(len(relevant), k) if relevant else 0.0
    return precision, recall, ap


def evaluate(model: ContentRecommender, test: pd.DataFrame, max_users: int = 1000):
    liked = test[test.stars >= config.LIKE_THRESHOLD].groupby("user_id")["business_id"].apply(set)
    users = list(liked.index)[:max_users]
    P, R, AP = [], [], []
    for u in users:
        try:
            recs = model.recommend(u)["business_id"].tolist()
        except ValueError:
            continue
        p, r, ap = precision_recall_ap(recs, liked[u])
        P.append(p); R.append(r); AP.append(ap)
    return {"users_evaluated": len(P),
            "Precision@5": float(np.mean(P)),
            "Recall@5": float(np.mean(R)),
            "MAP@5": float(np.mean(AP))}


def evaluate_popularity_baseline(train: pd.DataFrame, test: pd.DataFrame, max_users: int = 1000):
    """Baseline: the 5 most popular unseen businesses (most reviews in the training set)."""
    pop = train["business_id"].value_counts().index.tolist()
    seen = train.groupby("user_id")["business_id"].apply(set)
    liked = test[test.stars >= config.LIKE_THRESHOLD].groupby("user_id")["business_id"].apply(set)
    P, R, AP = [], [], []
    for u in list(liked.index)[:max_users]:
        if u not in seen.index:
            continue
        recs = [b for b in pop if b not in seen[u]][:config.TOP_N]
        p, r, ap = precision_recall_ap(recs, liked[u])
        P.append(p); R.append(r); AP.append(ap)
    return {"users_evaluated": len(P),
            "Precision@5": float(np.mean(P)),
            "Recall@5": float(np.mean(R)),
            "MAP@5": float(np.mean(AP))}
