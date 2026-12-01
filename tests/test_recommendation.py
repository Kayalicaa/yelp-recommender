import json

import joblib
import pandas as pd
import pytest
from scipy.sparse import issparse
from streamlit.testing.v1 import AppTest

import config
from src.evaluate import evaluate, evaluate_baselines, precision_recall_ap, target_cohort
from src.recommender import ContentRecommender, RecommendationUnavailable, RESULT_COLUMNS


@pytest.fixture
def catalog():
    return pd.DataFrame([
        ("only", "Only candidate", "Alpha", "pasta sauce"),
        ("other", "Out of town", "Beta", "pasta sauce"),
        ("anchor", "Anchor", " alpha ", "pasta sauce"),
        ("seen", "Seen and disliked", "Alpha", "vegetables"),
        ("missing", "Missing location", None, "pasta sauce"),
    ], columns=["business_id", "name", "city", "content"]).assign(stars=3.5, categories="Restaurants")


def ratings(rows):
    return pd.DataFrame(rows, columns=["user_id", "business_id", "stars"])


@pytest.fixture
def histories():
    return ratings([
        ("one", "anchor", 4), ("one", "seen", 1),
        ("none", "anchor", 5), ("none", "seen", 1), ("none", "only", 3),
        ("no_likes", "anchor", 2),
    ])


def test_only_eligible_candidates_are_ranked(catalog, histories):
    model = ContentRecommender(same_city=True).fit(catalog, histories)
    assert issparse(model.X)
    assert model.recommend("one")["business_id"].tolist() == ["only"]
    empty = model.recommend("none")
    assert empty.empty
    assert empty.columns.tolist() == [*RESULT_COLUMNS, "similarity", "ranking_score"]

    missing_city = ratings([("one", "missing", 5)])
    catalog.loc[catalog["business_id"] == "only", "city"] = ""
    assert ContentRecommender(same_city=True).fit(catalog, missing_city).recommend("one").empty


def test_ties_and_catalog_star_ratings_do_not_change_ranking(catalog):
    train = ratings([("user", "anchor", 5), ("user", "other", 4)])
    model = ContentRecommender(same_city=True, top_cities=1).fit(catalog, train)
    assert model.recommend("user")["business_id"].tolist() == ["only", "seen"]

    unrestricted = ContentRecommender().fit(catalog, train).recommend("user")
    changed = catalog.sample(frac=1, random_state=99).assign(stars=[5, 4, 3, 2, 1])
    repeated = ContentRecommender().fit(changed, train).recommend("user")
    assert repeated["business_id"].tolist() == ["missing", "only", "seen"]
    pd.testing.assert_frame_equal(unrestricted.drop(columns="stars"), repeated.drop(columns="stars"))


def test_hybrid_keeps_cosine_similarity_separate(catalog):
    train = ratings([("user", "anchor", 5), ("other_user", "only", 3)])
    results = ContentRecommender(pop_weight=0.3).fit(catalog, train).recommend("user")
    by_id = results.set_index("business_id")
    assert results.iloc[0]["business_id"] == "only"
    assert by_id.loc["only", "similarity"] == pytest.approx(by_id.loc["missing", "similarity"])
    assert by_id.loc["only", "ranking_score"] - by_id.loc["only", "similarity"] == pytest.approx(0.3)


def test_explicit_model_and_user_errors(catalog, histories):
    with pytest.raises(RuntimeError, match="Fit the recommender"):
        ContentRecommender().recommend("one")
    for value in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="top_cities"):
            ContentRecommender(top_cities=value)
    with pytest.raises(ValueError, match="empty business catalog"):
        ContentRecommender().fit(catalog.iloc[:0], histories)
    with pytest.raises(ValueError, match="duplicate business_id"):
        ContentRecommender().fit(pd.concat([catalog, catalog]), histories)
    with pytest.raises(ValueError, match="outside the catalog"):
        ContentRecommender().fit(catalog, histories.assign(business_id="outside"))

    catalog.loc[catalog["business_id"] == "anchor", "content"] = ""
    model = ContentRecommender().fit(catalog, histories)
    for n in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="n must be a positive integer"):
            model.recommend("one", n)
    for user, reason in (("one", "zero_profile"), ("unseen", "unknown_user"), ("no_likes", "no_likes")):
        with pytest.raises(RecommendationUnavailable) as error:
            model.recommend(user)
        assert error.value.reason == reason


def test_metrics_with_duplicates_and_short_lists():
    assert precision_recall_ap(["x", "a", "a", "b"], {"a", "b", "c"}, 4) == pytest.approx(
        (0.5, 2 / 3, 1 / 3)
    )
    assert precision_recall_ap(["a"], {"a", "b"}, 5) == pytest.approx((0.2, 0.5, 0.5))
    assert precision_recall_ap(["a", "b", "c"], {"a", "b", "c"}, 2) == (1, 2 / 3, 1)


def test_joint_cohort_and_empty_json(catalog, histories):
    model = ContentRecommender(same_city=True).fit(catalog, histories)
    test = ratings([
        ("one", "only", 4), ("no_likes", "only", 5), ("unseen", "only", 4),
        ("none", "other", 5), ("irrelevant", "other", 3),
    ])
    cohort = target_cohort(test)
    results = evaluate(model, cohort=cohort, k=2)
    assert results["target_users"] == 4
    assert results["users_with_recommendations"] == 1
    assert results["recommendation_failures"] == {
        "no_eligible_candidates": 1, "no_likes": 1, "unknown_user": 1,
    }
    assert results["Precision@2"] == 0.125
    assert results["Recall@2"] == results["MAP@2"] == 0.25

    baselines = evaluate_baselines(model, cohort, k=2)
    assert all(result["target_users"] == results["target_users"] for result in baselines.values())
    assert baselines["city_popularity_baseline"] == results
    assert baselines["popularity_baseline"]["users_with_recommendations"] == 2

    empty = evaluate(model, cohort=target_cohort(test.assign(stars=2)), k=2)
    assert empty["target_users"] == empty["users_with_recommendations"] == 0
    assert empty["status"] == "no_target_users"
    assert json.loads(json.dumps(empty, allow_nan=False))["MAP@2"] is None


def test_expected_cohort_sampling_and_unexpected_errors(catalog, histories, monkeypatch):
    test = ratings([(f"user-{i}", "only", 5) for i in range(20)])
    sample = target_cohort(test, 5, seed=42)
    assert len(sample) == 5
    assert sample == target_cohort(test.iloc[::-1], 5, seed=42)
    model = ContentRecommender().fit(catalog, histories)

    def broken(user, k):
        raise ValueError("unexpected scoring error")

    monkeypatch.setattr(model, "recommend", broken)
    with pytest.raises(ValueError, match="unexpected scoring error"):
        evaluate(model, cohort=sample)


def test_streamlit_missing_model_and_short_empty_or_invalid_requests(tmp_path, monkeypatch, catalog, histories):
    monkeypatch.setenv("YELP_MODEL_DIR", str(tmp_path))
    app = AppTest.from_file(str(config.ROOT / "app.py")).run()
    assert not app.exception
    assert "python run_pipeline.py" in app.info[0].value

    joblib.dump(ContentRecommender(same_city=True).fit(catalog, histories), tmp_path / "recommender.joblib")
    app.run()
    app.button[0].click().run()
    assert "Please enter" in app.warning[0].value
    app.text_input[0].set_value("unknown")
    app.button[0].click().run()
    assert "Unknown user" in app.warning[0].value
    app.text_input[0].set_value("no_likes")
    app.button[0].click().run()
    assert "no liked businesses" in app.warning[0].value
    app.text_input[0].set_value("one")
    app.button[0].click().run()
    assert "1 eligible" in app.info[0].value
    assert any("Only candidate" in item.value for item in app.markdown)
    app.text_input[0].set_value("none")
    app.button[0].click().run()
    assert "No eligible unseen restaurants" in app.info[0].value
    assert not app.exception
