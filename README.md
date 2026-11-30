# Yelp Content-Based Recommendation System

Content-based restaurant recommender built on the Yelp Open Dataset (Pennsylvania restaurants).
Main model: TF-IDF over business content (categories, attributes, city) plus text of training reviews,
user profile = star-weighted average of liked businesses, cosine similarity, same-city constraint.

## Setup
```
pip install -r requirements.txt
```
Download `yelp-dataset` from Kaggle and place `yelp_academic_dataset_business.json` and
`yelp_academic_dataset_review.json` under `data/raw/`.

## Run order
```
python -m src.data_loading     # subset + activity filter
python -m src.preprocessing    # cleaning + content field
python -m src.split            # per-user 80/20 split
python -m src.review_text      # review texts for the content field
python experiment.py val       # model selection on a validation split (test set untouched)
python experiment.py final     # final comparison on the test set
python run_pipeline.py         # train + save main model + metrics
streamlit run app.py           # GUI
```

## Team responsibilities
| Person | Responsibility |
|--------|----------------|
| A | data_loading, preprocessing, review_text, dataset table / EDA figures, report: Dataset + Preprocessing |
| B | split, recommender, evaluate, experiments, result tables/figures, report: Methodology + Results + Discussion |
| C | app.py (GUI), pipeline figure, GUI screenshot, report: Introduction + System Design + Conclusion + LaTeX/IEEE + references |
