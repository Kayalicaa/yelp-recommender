# Yelp Content-Based Recommendation System

This project recommends restaurants using sparse TF-IDF, a star-weighted average of the restaurants a user liked in training, and cosine similarity. It includes same-city and popularity-weighted variants, two popularity baselines, and a Streamlit interface.

## Setup

Verified on Windows with Python 3.11.9. GitHub Actions uses Python 3.11 on Ubuntu. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
```

On macOS or Linux, create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`. NLTK's English stopwords and WordNet are required by preprocessing. Install them once with the downloader command before running the pipeline.

## Real Yelp data

Place these line-delimited JSON files from the [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/) under `data/raw/`:

- `yelp_academic_dataset_business.json`
- `yelp_academic_dataset_review.json`

Run these commands in order. If the demo was opened in the same PowerShell session, clear the demo model path with `Remove-Item Env:YELP_MODEL_DIR` before training on Yelp data.

```sh
python -m src.data_loading
python -m src.preprocessing
python -m src.split
python -m src.review_text
python experiment.py val
python experiment.py final
python run_pipeline.py
python -m streamlit run app.py
```

The preparation steps keep businesses in Pennsylvania with the exact `Restaurants` category. Missing and invalid review ratings are counted separately and removed. Valid ratings are whole numbers from 1 to 5. For each user–business pair, keep the review with the latest date in UTC and the greatest review ID in lexicographic order if dates tie. Preprocessing repeats the activity filter until every remaining user has at least 20 interactions and every business at least 10. It writes removal counts to `data/processed/data_quality.json`. Invalid JSONL records report their file and line number.

The random per-user split uses seed 42 and holds out 20% of each history, rounded up for histories of at least five reviews. Shorter histories stay in training. The same split procedure partitions training into `train_sub` and validation. Validation can run with no test Parquet file present.

Validation compares all nine variants and both baselines. For cohorts over 1,000, it samples target users once with seed 42. Selection uses validation MAP@5, then Recall@5, then Precision@5, then the lowest variant number. The chosen representation and model settings are saved in `data/model/model_selection.json`. If validation has no target users, the selection file records the preset variant 8. Rerun validation after changing the data or variant settings.

Final evaluation uses all test target users and compares the fixed variants 1, 3, 8, and 9 plus the chosen variant if it is outside that set. `run_pipeline.py` reads the same saved selection to train on the full training split and writes `recommender.joblib` and `metrics.json`. Comparison CSVs and the selected model are under `data/model/`. The existing report tables and figures can be regenerated with `python report_assets.py` after final evaluation.

## Synthetic demo and tests

```powershell
python demo.py
$env:YELP_MODEL_DIR = "data/demo/model"
python -m streamlit run app.py
```

On macOS or Linux, start the UI with `YELP_MODEL_DIR=data/demo/model python -m streamlit run app.py`. Try `demo-user-00`. The demo generates 12 businesses and 96 reviews in JSONL, prepares the data, trains and saves the model, writes metrics, and verifies that the reloaded model produces identical recommendations. It uses the predetermined variant 8 (metadata, review text and same city), its own minimum activity thresholds (5 per user and 2 per business), and `min_df=1, max_df=1.0` for the small vocabulary. All demo files are written under `data/demo/`. Demo metrics describe the synthetic fixture only.

```sh
python -m pip install pytest
python -m pytest -q
```

## Recommendation and evaluation protocol

- A user profile uses training businesses rated at least 4 stars, weighted by those ratings. Every business in the user's training history is excluded from recommendation.
- Same-city variants use the two most frequent cities in the user's liked training history. City names are compared after trimming whitespace and case-folding. Count ties use alphabetical order of normalized city names. Missing or blank cities contribute no city and cannot qualify under the city constraint. A short list stays short and an empty candidate set returns an empty table with the usual columns.
- Unknown users, users with no likes, and users whose likes yield a zero TF-IDF profile have distinct messages. Requesting recommendations before fitting raises a runtime error. The recommended count and the city limit must be positive integers. Fitting rejects an empty catalog, duplicate business IDs and training interactions that refer to businesses outside the catalog.
- Equal ranking scores are ordered by business ID. Hybrid scores add a weighted, normalized log count of training reviews to cosine similarity. Results expose cosine similarity and ranking score separately. Yelp aggregate business stars are display metadata.
- The global popularity baseline ranks unseen businesses observed in training by training review count. The city-constrained popularity baseline uses the city variants' eligible catalog, including eligible businesses with zero training reviews. Both break count ties by business ID.
- TF-IDF uses the prepared catalog's available categories, attributes and city metadata. This catalog is filtered for activity before the split and its static features are available at every stage, including for businesses without a training interaction. Review-text documents use `train_sub` in validation and `train` in final evaluation. Each text document takes up to 30 reviews per business in ascending review ID order and up to 600 characters per review. Missing training text produces an explicit error. The review-text variants also change the TF-IDF settings, so their score differences reflect both text and vectorizer settings.

### Metrics

A relevant restaurant is a distinct held-out business rated at least 4 stars by the user. Each method uses the same target users with at least one relevant business. Users with no recommendations contribute zero to all three metrics. Output includes target count, count receiving recommendations, and reason counts for empty results.

| Metric | Per-user calculation |
|--------|----------------------|
| Precision@k | Distinct relevant hits in the first `k` positions divided by `k`, including when fewer than `k` restaurants qualify |
| Recall@k | Distinct relevant hits divided by the user's total distinct relevant businesses |
| MAP@k | Mean across users of average precision at `k`. Per-user average precision sums precision at each first hit's rank and divides by `min(k, relevant count)`. |

Duplicate recommendations occupy their original positions and can earn credit only once. With no target users, the status is `no_target_users` and metrics are JSON `null` or empty CSV cells.

## GUI behavior and validation states

The Streamlit app (`app.py`) loads `recommender.joblib` from `config.model_dir()` and handles all user-facing states without editing code:

- **Valid user ID:** Displays up to 5 unseen restaurant recommendations with name, city, star rating, categories, and cosine similarity score, plus an expandable summary of the user's liked training restaurants.
- **Empty input:** Shows a warning prompting the user to enter a User ID.
- **Unknown user / no liked history / zero profile:** Displays the corresponding `RecommendationUnavailable` warning message cleanly.
- **No eligible unseen candidates:** Displays an informational message instead of an empty list.

## Team responsibilities

| Member | Responsibility |
|--------|----------------|
| Mustafa Kayalıca | `data_loading`, `preprocessing`, `review_text`, `report_assets`, dataset table / EDA figures, report: Dataset + Preprocessing |
| Burkay Çakar | `split`, `recommender`, `evaluate`, `experiment`, `demo`, tests & CI, result tables/figures, report: Methodology + Results + Discussion |
| Ata Eren Atlı | `app.py` (Streamlit GUI), GUI tests & error-state verification, `README.md`, pipeline figure, GUI screenshots, report: Introduction + System Design + Conclusion + LaTeX/IEEE + references |
