"""Train the selected model, evaluate on the test split, and save it for Streamlit."""
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

import config
from experiment import business_tables, fit_variant, load_selection, write_json
from src.evaluate import evaluate, evaluate_baselines, target_cohort


def main(*, processed_dir=None, model_dir=None):
    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    model_dir = config.model_dir() if model_dir is None else model_dir
    selection = load_selection(model_dir)
    spec = selection["selected"]
    biz = pd.read_parquet(processed_dir / "business.parquet")
    train = pd.read_parquet(processed_dir / "train.parquet")
    tables = business_tables(biz, train, processed_dir, [spec])
    model = fit_variant(spec, tables, train)
    test = pd.read_parquet(processed_dir / "test.parquet")
    cohort = target_cohort(test)
    results = {
        "model_selection": selection,
        "main_model": evaluate(model, cohort=cohort),
        **evaluate_baselines(model, cohort),
    }
    # Publish the model only after serialization has completed successfully.
    with TemporaryDirectory(dir=model_dir) as temporary:
        staged = Path(temporary)
        joblib.dump(model, staged / "recommender.joblib")
        write_json(staged / "metrics.json", results)
        (staged / "metrics.json").replace(model_dir / "metrics.json")
        (staged / "recommender.joblib").replace(model_dir / "recommender.joblib")
    print(f"Saved variant {spec['variant']} and test metrics in {model_dir}.")
    return model


if __name__ == "__main__":
    main()
