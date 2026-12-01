"""Select on validation and compare the selected variant on the held-out test set."""
import argparse
import json

import pandas as pd

import config
from src.evaluate import evaluate, evaluate_baselines, target_cohort
from src.preprocessing import clean_text
from src.recommender import ContentRecommender
from src.review_text import add_text_to_content, build_text_docs
from src.split import split_per_user

SELECTION_FILE = "model_selection.json"
DEFAULT_VARIANT = 8
VALIDATION_USER_LIMIT = 1000
FINAL_VARIANTS = (1, 3, 8, 9)


def variant_specs(text_tfidf=None):
    text_tfidf = config.TEXT_TFIDF if text_tfidf is None else text_tfidf
    variants = [
        ("content (category+attributes+city)", "metadata", False, 0.0),
        ("category only", "category", False, 0.0),
        ("content + same city", "metadata", True, 0.0),
        ("category only + same city", "category", True, 0.0),
        ("category + city + popularity 0.1", "category", True, 0.1),
        ("category + city + popularity 0.3", "category", True, 0.3),
        ("content + review text", "review_text", False, 0.0),
        ("content + review text + same city", "review_text", True, 0.0),
        ("content + review text + same city + popularity 0.3", "review_text", True, 0.3),
    ]
    return {
        i: {
            "variant": i,
            "name": f"{i}) {name}",
            "content": content,
            "model_parameters": {
                "same_city": city,
                "top_cities": 2,
                "pop_weight": weight,
                "tfidf_kwargs": dict(text_tfidf) if content == "review_text" else {
                    "max_features": config.TFIDF_MAX_FEATURES
                },
            },
        }
        for i, (name, content, city, weight) in enumerate(variants, start=1)
    }


def read_review_text(processed_dir):
    path = processed_dir / "review_text.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run python -m src.review_text.")
    return pd.read_parquet(path)


def business_tables(biz, train, processed_dir, specs):
    modes = {spec["content"] for spec in specs}
    tables = {"metadata": biz}
    if "category" in modes:
        categories = biz["categories"].fillna("").str.replace(",", " ").map(clean_text)
        tables["category"] = biz.assign(content=categories)
    if "review_text" in modes:
        docs = build_text_docs(train, read_review_text(processed_dir))
        tables["review_text"] = add_text_to_content(biz, docs)
    return tables


def fit_variant(spec, tables, train):
    return ContentRecommender(**spec["model_parameters"]).fit(tables[spec["content"]], train)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def default_selection(specs, source):
    return {"source": source, "selected": specs[DEFAULT_VARIANT]}


def load_selection(model_dir):
    path = model_dir / SELECTION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run python experiment.py val first.")
    return json.loads(path.read_text(encoding="utf-8"))


def select_on_validation(specs, metrics):
    k = config.TOP_N
    if metrics[DEFAULT_VARIANT]["status"] == "no_target_users":
        return default_selection(specs, "no_validation_targets")
    # Use MAP first, then Recall, then Precision and finally the variant number.
    winner = max(metrics, key=lambda i: (
        metrics[i][f"MAP@{k}"], metrics[i][f"Recall@{k}"], metrics[i][f"Precision@{k}"], -i,
    ))
    return {
        "source": "validation",
        "selected": specs[winner],
        "validation_metrics": metrics[winner],
    }


def compare(specs, biz, train, processed_dir, cohort, selected_id=None):
    tables = business_tables(biz, train, processed_dir, specs.values())
    scores = {}
    rows = []
    for variant_id, spec in specs.items():
        model = fit_variant(spec, tables, train)
        scores[variant_id] = evaluate(model, cohort=cohort)
        rows.append({
            "model": spec["name"],
            "selected": variant_id == selected_id,
            **scores[variant_id],
        })
    baseline_names = {
        "popularity_baseline": "baseline: global popularity",
        "city_popularity_baseline": "baseline: city-constrained popularity",
    }
    # Both methods share the same catalog, and all experiment variants use two top cities.
    for key, result in evaluate_baselines(model, cohort).items():
        rows.append({"model": baseline_names[key], "selected": False, **result})
    frame = pd.DataFrame(rows)
    frame["recommendation_failures"] = frame["recommendation_failures"].map(json.dumps)
    return frame, scores


def main(argv=None, *, processed_dir=None, model_dir=None, text_tfidf=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("val", "final"))
    args = parser.parse_args(argv)

    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    model_dir = config.model_dir() if model_dir is None else model_dir
    specs = variant_specs(text_tfidf)
    biz = pd.read_parquet(processed_dir / "business.parquet")
    train = pd.read_parquet(processed_dir / "train.parquet")
    model_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "val":
        train_sub, validation = split_per_user(train)
        cohort = target_cohort(validation, VALIDATION_USER_LIMIT)
        frame, scores = compare(specs, biz, train_sub, processed_dir, cohort)
        selection = select_on_validation(specs, scores)
        frame["selected"] = frame["model"] == selection["selected"]["name"]
        write_json(model_dir / SELECTION_FILE, selection)
        output = "experiment_validation.csv"
    else:
        selection = load_selection(model_dir)
        selected = selection["selected"]
        selected_id = selected["variant"]
        specs[selected_id] = selected
        # Keep the final comparison fixed in advance and always include the selected variant.
        included = sorted(set(FINAL_VARIANTS) | {selected_id})
        test = pd.read_parquet(processed_dir / "test.parquet")
        cohort = target_cohort(test)
        frame, _ = compare(
            {variant_id: specs[variant_id] for variant_id in included},
            biz, train, processed_dir, cohort, selected_id,
        )
        output = "final_test_results.csv"
    frame.to_csv(model_dir / output, index=False)
    print(frame.round(4).to_string(index=False))
    return frame


if __name__ == "__main__":
    main()
