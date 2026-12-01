import json
import subprocess
import sys

import joblib
import pandas as pd
import pytest

import config
import demo
import experiment
import report_assets
import run_pipeline
from src import data_loading, preprocessing, review_text
from src.split import split_per_user


def test_synthetic_demo_from_jsonl_and_model_reload(tmp_path):
    reloaded = demo.main(tmp_path)
    assert (tmp_path / "raw" / config.REVIEW_FILE.name).is_file()
    assert len(pd.read_parquet(tmp_path / "processed" / "reviews.parquet")) == 96
    model_dir = tmp_path / "model"
    selection = json.loads((model_dir / experiment.SELECTION_FILE).read_text())
    assert selection["source"] == "synthetic_default"
    assert selection["selected"]["variant"] == 8
    metrics = json.loads((model_dir / "metrics.json").read_text())
    assert metrics["main_model"]["target_users"] > 0
    assert metrics["model_selection"] == selection
    results = reloaded.recommend("demo-user-00")
    assert not results.empty
    pd.testing.assert_frame_equal(
        results, joblib.load(model_dir / "recommender.joblib").recommend("demo-user-00")
    )


def test_validation_and_final_learn_only_their_training_text(tmp_path, monkeypatch):
    business_file, review_file = demo.write_fixture(tmp_path / "raw")
    processed_dir, model_dir = tmp_path / "processed", tmp_path / "model"
    data_loading.main(business_file, review_file, processed_dir)
    preprocessing.main(processed_dir, **demo.DEMO_ACTIVITY)
    reviews = pd.read_parquet(processed_dir / "reviews.parquet")
    train, test = split_per_user(reviews)
    train_sub, validation = split_per_user(train)
    train.to_parquet(processed_dir / "train.parquet")

    def run(mode):
        return experiment.main(
            [mode], processed_dir=processed_dir, model_dir=model_dir, text_tfidf=demo.DEMO_TFIDF
        )

    with pytest.raises(FileNotFoundError, match="python -m src.review_text"):
        run("val")

    review_text.main(review_file, processed_dir)
    text_path = processed_dir / "review_text.parquet"
    texts = pd.read_parquet(text_path)
    for frame, token in (
        (train_sub, "sharedtrainingword"),
        (validation, "validationsecretword"),
        (test, "testsecretword"),
    ):
        selected = texts["review_id"].isin(frame["review_id"])
        texts.loc[selected, "text"] += " " + token
    texts.to_parquet(text_path)

    fit = experiment.fit_variant
    observed = []

    def capture_text_variant(spec, tables, train_rows):
        model = fit(spec, tables, train_rows)
        if spec["variant"] == 8:
            observed.append(((" ".join(tables["review_text"]["content"])).split(),
                             model.vectorizer.vocabulary_))
        return model

    monkeypatch.setattr(experiment, "fit_variant", capture_text_variant)
    assert not (processed_dir / "test.parquet").exists()
    validation_results = run("val")
    assert validation_results["target_users"].nunique() == 1
    assert len(validation_results) == 11
    selection = experiment.load_selection(model_dir)
    assert selection["source"] == "validation"
    assert validation_results.loc[validation_results["selected"], "model"].item() == selection["selected"]["name"]
    for learned in observed[0]:
        assert "sharedtrainingword" in learned
        assert "validationsecretword" not in learned
        assert "testsecretword" not in learned

    test.to_parquet(processed_dir / "test.parquet")
    final_results = run("final")
    assert final_results.loc[final_results["selected"], "model"].item() == selection["selected"]["name"]
    assert final_results["target_users"].nunique() == 1
    for learned in observed[1]:
        assert "sharedtrainingword" in learned
        assert "validationsecretword" in learned
        assert "testsecretword" not in learned

    model = run_pipeline.main(processed_dir=processed_dir, model_dir=model_dir)
    spec = selection["selected"]["model_parameters"]
    assert (model.same_city, model.top_cities, model.pop_weight) == (
        spec["same_city"], spec["top_cities"], spec["pop_weight"],
    )
    for key, value in spec["tfidf_kwargs"].items():
        assert model.vectorizer.get_params()[key] == value
    metrics = json.loads((model_dir / "metrics.json").read_text())
    assert metrics["model_selection"] == selection
    for name in ("Precision@5", "Recall@5", "MAP@5"):
        assert metrics["main_model"][name] == final_results.loc[final_results["selected"], name].item()

    test.assign(stars=1).to_parquet(processed_dir / "test.parquet")
    run("final")
    run_pipeline.main(processed_dir=processed_dir, model_dir=model_dir)
    saved = (model_dir / "metrics.json").read_text()
    assert "NaN" not in saved and "Infinity" not in saved
    assert json.loads(saved)["main_model"]["MAP@5"] is None

    report_dir = tmp_path / "reports"
    report_assets.main(processed_dir=processed_dir, model_dir=model_dir, out=report_dir)
    assert (report_dir / "fig_performance.png").stat().st_size > 0
    quality = json.loads((report_dir / "data_quality.json").read_text())
    assert quality["duplicate_user_business_reviews_removed"] == quality["reviews_removed_by_activity_filter"] == 0


def test_invalid_cli_mode_fails_before_reading_data(tmp_path):
    invocation = subprocess.run(
        [sys.executable, str(config.ROOT / "experiment.py"), "invalid"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert invocation.returncode == 2
    assert "invalid choice" in invocation.stderr
    assert "Traceback" not in invocation.stderr


def test_imports_do_not_download_or_generate_outputs(tmp_path):
    script = """
import sys
from pathlib import Path
import config
import nltk

def fail(*args, **kwargs):
    raise AssertionError("import tried to download NLTK data")

nltk.download = fail
config.ROOT = Path(sys.argv[1])
config.MODEL_DIR = config.PROCESSED_DIR = config.ROOT / "unexpected"
import src.data_loading, src.preprocessing, src.split, src.review_text
import experiment, run_pipeline, report_assets
assert not any(config.ROOT.iterdir())
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=config.ROOT, check=True)
