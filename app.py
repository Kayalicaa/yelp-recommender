"""Streamlit UI for the trained Yelp recommender."""
import joblib
import streamlit as st

import config
from src.recommender import RecommendationUnavailable


@st.cache_resource
def load_model(path, modified_ns):
    return joblib.load(path)


def format_city(value) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else "City unavailable"


def format_categories(value) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else "Uncategorized"


def liked_history_for_user(model, user_id: str, limit: int = 5):
    """Return top liked training restaurants for the given user to explain the profile."""
    liked = model.train[
        (model.train["user_id"] == user_id) & (model.train["stars"] >= config.LIKE_THRESHOLD)
    ]
    if liked.empty:
        return liked
    cols = ["business_id", "name", "city", "categories"]
    merged = liked.merge(model.catalog.biz[cols], on="business_id", how="inner")
    return merged.sort_values(["stars", "name"], ascending=[False, True]).head(limit)


def main():
    st.set_page_config(page_title="Yelp Recommender", layout="centered")
    st.title("Yelp Content-Based Restaurant Recommender")
    model_path = config.model_dir() / "recommender.joblib"
    if not model_path.is_file():
        st.info(
            "Model file missing. Run `python run_pipeline.py` after validation, "
            "or `python demo.py` for the synthetic demo."
        )
        return

    model = load_model(model_path, model_path.stat().st_mtime_ns)
    if getattr(model, "catalog", None) is None:
        st.info("This model needs to be retrained. Run `python run_pipeline.py` after validation.")
        return

    sample_users = model.train["user_id"].drop_duplicates().head(5).tolist()
    st.caption("Example user IDs: " + ", ".join(sample_users))

    user_id = st.text_input("User ID", placeholder="Paste a Yelp user ID...").strip()
    if not st.button("Get Recommendations"):
        return
    if not user_id:
        st.warning("Please enter a User ID.")
        return
    try:
        recommendations = model.recommend(user_id)
    except RecommendationUnavailable as exc:
        st.warning(str(exc))
        return
    if recommendations.empty:
        st.info("No eligible unseen restaurants were found for this user.")
        return

    count = len(recommendations)
    if count < config.TOP_N:
        st.info(f"Showing the {count} eligible restaurant(s) found. Up to {config.TOP_N} can be shown.")
    else:
        st.success(f"Top {count} recommendations for {user_id}:")

    for rank, row in enumerate(recommendations.itertuples(index=False), start=1):
        city = format_city(row.city)
        categories = format_categories(row.categories)
        st.markdown(f"**{rank}. {row.name}** ({city}, ⭐ {row.stars})")
        st.write(f"Categories: {categories}  |  Similarity: {row.similarity:.3f}")

    liked_history = liked_history_for_user(model, user_id)
    if not liked_history.empty:
        with st.expander("Based on liked restaurants in training history"):
            for item in liked_history.itertuples(index=False):
                st.write(
                    f"- **{item.name}** ({format_city(item.city)}, rated {item.stars:.1f}⭐) — "
                    f"{format_categories(item.categories)}"
                )


if __name__ == "__main__":
    main()
