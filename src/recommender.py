"""STEP 4 - Vectorization, similarity and recommendation generation. [Person B]

Pipeline:
  content text --TF-IDF--> business vectors
  user profile = star-weighted average of the vectors of businesses the user liked (>= 4 stars)
  cosine_similarity(profile, all businesses) -> remove already-seen ones -> top-5
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import config


class ContentRecommender:
    def __init__(self, pop_weight: float = 0.0, same_city: bool = False, top_cities: int = 2,
                 tfidf_kwargs: dict = None):
        """pop_weight: weight of the popularity prior (0 = purely content-based)
        same_city : if True, recommendations come only from the city/cities the user liked most
        """
        self.pop_weight = pop_weight
        self.same_city = same_city
        self.top_cities = top_cities
        kw = {"max_features": config.TFIDF_MAX_FEATURES}
        kw.update(tfidf_kwargs or {})
        self.vectorizer = TfidfVectorizer(**kw)
        self.biz = None
        self.X = None
        self.train = None
        self.idx = {}

    def fit(self, biz: pd.DataFrame, train: pd.DataFrame):
        self.biz = biz.reset_index(drop=True)
        self.train = train
        self.X = self.vectorizer.fit_transform(self.biz["content"])
        self.idx = {b: i for i, b in enumerate(self.biz["business_id"])}
        # For speed, prepare user histories once: user_id -> (business_ids, stars)
        counts = train["business_id"].value_counts()
        pop = np.log1p(self.biz["business_id"].map(counts).fillna(0).values)
        self.pop = pop / pop.max() if pop.max() > 0 else pop
        self.city_arr = self.biz["city"].fillna("").values
        self.history = {u: (g["business_id"].values, g["stars"].values)
                        for u, g in train.groupby("user_id")}
        return self

    def user_profile(self, user_id: str):
        bids, stars = self.history[user_id]
        pairs = [(self.idx[b], s) for b, s in zip(bids, stars)
                 if s >= config.LIKE_THRESHOLD and b in self.idx]
        if not pairs:
            return None
        rows = [r for r, _ in pairs]
        w = np.array([s for _, s in pairs]).reshape(-1, 1)
        prof = np.asarray((self.X[rows].multiply(w)).sum(axis=0) / w.sum())
        return prof

    def recommend(self, user_id: str, n: int = config.TOP_N) -> pd.DataFrame:
        """Raises ValueError for an unknown user or when no profile exists (the GUI shows the message)."""
        if user_id not in self.history:
            raise ValueError("Unknown user ID.")
        prof = self.user_profile(user_id)
        if prof is None:
            raise ValueError("This user has no liked businesses, so a profile could not be built.")
        sims = cosine_similarity(prof, self.X).ravel()
        if self.pop_weight:
            sims = sims + self.pop_weight * self.pop
        if self.same_city:
            bids, stars = self.history[user_id]
            liked_cities = [self.city_arr[self.idx[b]] for b, s in zip(bids, stars)
                            if s >= config.LIKE_THRESHOLD and b in self.idx]
            top = pd.Series(liked_cities).value_counts().index[:self.top_cities]
            sims = np.where(np.isin(self.city_arr, top), sims, -1.0)
        # Tie-breaker: among equal similarities (identical content) the higher-rated business comes first
        sims = sims + 1e-4 * (self.biz["stars"].values / 5.0)
        for b in self.history[user_id][0]:
            if b in self.idx:
                sims[self.idx[b]] = -1          # exclude already-seen businesses
        top = np.argsort(-sims)[:n]
        out = self.biz.iloc[top][["business_id", "name", "categories", "city", "stars"]].copy()
        out["similarity"] = sims[top]
        return out.reset_index(drop=True)
