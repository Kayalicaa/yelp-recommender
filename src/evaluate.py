"""Evaluate every method on the same held-out users."""
from collections import Counter
import random

import numpy as np
import pandas as pd

import config
from src.data_loading import require_columns, require_ids
from src.recommender import CandidateCatalog, RecommendationUnavailable, require_positive_int


def precision_recall_ap(recommended: list, relevant: set, k: int = config.TOP_N):
    require_positive_int(k, "k")
    hits, ap = 0, 0.0
    credited = set()
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant and item not in credited:
            credited.add(item)
            hits += 1
            ap += hits / rank
    if not relevant:
        return 0.0, 0.0, 0.0
    return hits / k, hits / len(relevant), ap / min(len(relevant), k)


def target_cohort(held_out, max_users=None, *, seed=config.RANDOM_STATE):
    require_columns(held_out, ("stars", "user_id", "business_id"), "Held-out reviews")
    require_ids(held_out, ("user_id", "business_id"), "Held-out reviews")
    liked = held_out[held_out["stars"] >= config.LIKE_THRESHOLD]
    relevant = liked.groupby("user_id")["business_id"].agg(set).to_dict()
    if max_users is not None:
        require_positive_int(max_users, "max_users")
        if len(relevant) > max_users:
            users = sorted(random.Random(seed).sample(sorted(relevant), max_users))
            return {user: relevant[user] for user in users}
    return relevant


def evaluate_method(recommend, cohort, k):
    require_positive_int(k, "k")
    failures = Counter()
    received = 0
    metrics = []
    for user, relevant in cohort.items():
        try:
            recommendations = recommend(user, k)
        except RecommendationUnavailable as exc:
            failures[exc.reason] += 1
            recommendations = []
        else:
            if recommendations:
                received += 1
            else:
                failures["no_eligible_candidates"] += 1
        metrics.append(precision_recall_ap(recommendations, relevant, k))
    means = np.mean(metrics, axis=0).tolist() if metrics else [None] * 3
    return {
        "status": "ok" if cohort else "no_target_users",
        "target_users": len(cohort),
        "users_with_recommendations": received,
        "recommendation_failures": dict(sorted(failures.items())),
        **dict(zip((f"Precision@{k}", f"Recall@{k}", f"MAP@{k}"), means)),
    }


def evaluate(model, test=None, max_users=1000, *, cohort=None, k=config.TOP_N):
    if cohort is None:
        cohort = target_cohort(test, max_users)
    return evaluate_method(lambda user, n: model.recommend(user, n)["business_id"].tolist(), cohort, k)


def evaluate_popularity_baseline(train, test=None, max_users=1000, *, catalog=None, cohort=None,
                                 same_city=False, top_cities=2, k=config.TOP_N):
    """Rank unseen candidates by training review count, then by business ID."""
    require_positive_int(top_cities, "top_cities")
    if catalog is None:
        if same_city:
            raise ValueError("City-constrained popularity requires a business catalog.")
        biz = pd.DataFrame({"business_id": train["business_id"].unique(), "city": ""})
        catalog = CandidateCatalog(biz, train)
    if cohort is None:
        cohort = target_cohort(test, max_users)

    def recommend(user, n):
        rows = catalog.candidates(user, same_city=same_city, top_cities=top_cities)
        if not same_city:
            # The original global baseline ranks businesses observed in training.
            rows = rows[catalog.counts[rows] > 0]
        order = np.argsort(-catalog.counts[rows], kind="stable")[:n]
        return catalog.biz.iloc[rows[order]]["business_id"].tolist()

    return evaluate_method(recommend, cohort, k)


def evaluate_baselines(model, cohort, *, k=config.TOP_N):
    kwargs = dict(catalog=model.catalog, cohort=cohort, top_cities=model.top_cities, k=k)
    return {
        "popularity_baseline": evaluate_popularity_baseline(model.train, **kwargs),
        "city_popularity_baseline": evaluate_popularity_baseline(model.train, same_city=True, **kwargs),
    }
