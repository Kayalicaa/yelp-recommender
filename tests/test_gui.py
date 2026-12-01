import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

import config
from src.recommender import ContentRecommender


def _make_catalog():
    return pd.DataFrame(
        [
            ("b1", "Anchor Bistro", "Philadelphia", "italian pasta wine", 4.5, "Italian, Wine Bars"),
            ("b2", "Pasta House", "Philadelphia", "italian pasta dinner", 4.0, "Italian, Restaurants"),
            ("b3", "Vino Lounge", "Philadelphia", "wine pasta casual", 4.0, "Wine Bars, Italian"),
            ("b4", "Trattoria Roma", "Philadelphia", "italian wine pizza", 4.5, "Italian, Pizza"),
            ("b5", "Toscana Grill", "Philadelphia", "pasta grill italian", 3.5, "Italian, Grill"),
            ("b6", "Napoli Oven", "Philadelphia", "pizza pasta italian", 4.0, "Pizza, Italian"),
            ("b7", "No City Cafe", "", "coffee pastries", 3.5, ""),
        ],
        columns=["business_id", "name", "city", "content", "stars", "categories"],
    )


def _make_train():
    return pd.DataFrame(
        [
            ("valid-user", "b1", 5.0),
            ("no-likes-user", "b1", 2.0),
        ],
        columns=["user_id", "business_id", "stars"],
    )


def test_gui_top5_recommendations_and_liked_history_expander(tmp_path, monkeypatch):
    monkeypatch.setenv("YELP_MODEL_DIR", str(tmp_path))
    model = ContentRecommender(same_city=True).fit(_make_catalog(), _make_train())
    joblib.dump(model, tmp_path / "recommender.joblib")

    app = AppTest.from_file(str(config.ROOT / "app.py")).run()
    assert not app.exception
    assert "valid-user" in app.caption[0].value

    app.text_input[0].set_value("valid-user")
    app.button[0].click().run()

    assert not app.exception
    assert "Top 5 recommendations for valid-user" in app.success[0].value
    markdown_values = [item.value for item in app.markdown]
    assert sum(1 for value in markdown_values if value.startswith("**") and "⭐" in value) == 5
    assert sum(1 for value in markdown_values if "Similarity:" in value) == 5
    assert len(app.expander) == 1
    assert "Anchor Bistro" in app.expander[0].markdown[0].value


def test_gui_whitespace_only_input_shows_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("YELP_MODEL_DIR", str(tmp_path))
    model = ContentRecommender(same_city=True).fit(_make_catalog(), _make_train())
    joblib.dump(model, tmp_path / "recommender.joblib")

    app = AppTest.from_file(str(config.ROOT / "app.py")).run()
    app.text_input[0].set_value("   ")
    app.button[0].click().run()

    assert not app.exception
    assert "Please enter a User ID." in app.warning[0].value
