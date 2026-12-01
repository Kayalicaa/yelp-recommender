"""Sparse TF-IDF recommendations and shared candidate rules."""
from collections import Counter
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from src.data_loading import require_columns, require_ids, require_unique

RESULT_COLUMNS = ["business_id", "name", "categories", "city", "stars"]


def require_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


class RecommendationUnavailable(ValueError):
    """A known user-history condition that prevents recommendations."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


class CandidateCatalog:
    """Catalog sorted by business ID, with indexes derived from training history."""

    def __init__(self, biz, train):
        require_columns(biz, ("business_id", "city"), "Business catalog")
        require_columns(train, ("business_id", "user_id", "stars"), "Training reviews")
        require_ids(biz, ("business_id",), "Business catalog")
        require_ids(train, ("business_id", "user_id"), "Training reviews")
        require_unique(biz, "business_id", "Business catalog")
        self.biz = biz.sort_values("business_id").reset_index(drop=True)
        self.idx = {business_id: row for row, business_id in enumerate(self.biz["business_id"])}
        if not train["business_id"].isin(self.idx).all():
            raise ValueError("Training reviews reference business IDs outside the catalog.")
        stars = pd.to_numeric(train["stars"], errors="coerce")
        if not stars.isin([1, 2, 3, 4, 5]).all() or train["stars"].map(
            lambda value: isinstance(value, bool)
        ).any():
            raise ValueError("Training review stars must be integers from 1 to 5.")
        cities = self.biz["city"].fillna("").astype(str).str.strip().str.casefold()
        self.cities = cities.to_numpy()
        self.counts = self.biz["business_id"].map(train["business_id"].value_counts()).fillna(0).to_numpy()
        self.history = {}
        for user, rows in train.assign(stars=stars).groupby("user_id"):
            seen = rows["business_id"].map(self.idx).to_numpy(dtype=int)
            likes = rows["stars"].to_numpy() >= config.LIKE_THRESHOLD
            self.history[user] = (seen, seen[likes], rows["stars"].to_numpy()[likes])

    def user_history(self, user_id):
        if user_id not in self.history:
            raise RecommendationUnavailable("unknown_user", "Unknown user ID.")
        return self.history[user_id]

    def candidates(self, user_id, *, same_city=False, top_cities=2):
        seen, liked, _ = self.user_history(user_id)
        eligible = np.ones(len(self.biz), dtype=bool)
        eligible[seen] = False
        if same_city:
            if not len(liked):
                raise RecommendationUnavailable("no_likes", "This user has no liked businesses.")
            counts = Counter(city for city in self.cities[liked] if city)
            cities = sorted(counts, key=lambda city: (-counts[city], city))[:top_cities]
            eligible &= np.isin(self.cities, cities)
        return np.flatnonzero(eligible)


class ContentRecommender:
    def __init__(self, pop_weight: float = 0.0, same_city: bool = False, top_cities: int = 2,
                 tfidf_kwargs: dict | None = None):
        require_positive_int(top_cities, "top_cities")
        if not np.isfinite(pop_weight) or pop_weight < 0:
            raise ValueError("pop_weight must be finite and nonnegative.")
        self.pop_weight = pop_weight
        self.same_city = same_city
        self.top_cities = top_cities
        settings = {"max_features": config.TFIDF_MAX_FEATURES, **(tfidf_kwargs or {})}
        self.vectorizer = TfidfVectorizer(**settings)
        self.catalog = None
        self.X = None
        self.train = None

    def fit(self, biz: pd.DataFrame, train: pd.DataFrame):
        require_columns(biz, [*RESULT_COLUMNS, "content"], "Business catalog")
        if biz.empty:
            raise ValueError("Cannot fit a recommender with an empty business catalog.")
        catalog = CandidateCatalog(biz, train)
        vectorizer = clone(self.vectorizer)
        matrix = vectorizer.fit_transform(catalog.biz["content"].fillna(""))
        pop = np.log1p(catalog.counts)
        self.vectorizer = vectorizer
        self.pop = pop / pop.max() if pop.max() else pop
        self.catalog = catalog
        self.X = matrix
        self.train = train
        return self

    def user_profile(self, user_id: str):
        if self.catalog is None:
            raise RuntimeError("Fit the recommender before requesting a user profile or recommendations.")
        _, liked, weights = self.catalog.user_history(user_id)
        if not len(liked):
            raise RecommendationUnavailable("no_likes", "This user has no liked businesses.")
        weighted = self.X[liked].multiply(weights[:, None]).sum(axis=0)
        profile = np.asarray(weighted / weights.sum())
        if not np.any(profile):
            raise RecommendationUnavailable(
                "zero_profile", "This user's liked businesses have no usable TF-IDF features."
            )
        return profile

    def recommend(self, user_id: str, n: int = config.TOP_N) -> pd.DataFrame:
        require_positive_int(n, "n")
        profile = self.user_profile(user_id)
        candidates = self.catalog.candidates(
            user_id, same_city=self.same_city, top_cities=self.top_cities
        )
        similarity = (
            cosine_similarity(profile, self.X[candidates]).ravel() if candidates.size else np.empty(0)
        )
        scores = similarity + self.pop_weight * self.pop[candidates]
        order = np.argsort(-scores, kind="stable")[:n]
        out = self.catalog.biz.iloc[candidates[order]][RESULT_COLUMNS].copy()
        out["similarity"] = similarity[order]
        out["ranking_score"] = scores[order]
        return out.reset_index(drop=True)
