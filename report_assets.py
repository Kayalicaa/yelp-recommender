"""Generate the existing report tables and figures after data prep and final evaluation."""
import json

import pandas as pd

import config

BLUE, GRAY, ORANGE = "#2a6f97", "#8d99ae", "#e07a5f"


def main(*, processed_dir=None, model_dir=None, out=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    processed_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    model_dir = config.model_dir() if model_dir is None else model_dir
    out = config.ROOT / "report_assets" if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 200})
    biz = pd.read_parquet(processed_dir / "business.parquet")
    biz_raw = pd.read_parquet(processed_dir / "business_raw.parquet")
    rev = pd.read_parquet(processed_dir / "reviews.parquet")
    train = pd.read_parquet(processed_dir / "train.parquet")
    test = pd.read_parquet(processed_dir / "test.parquet")

    # ---------- Table 1: dataset summary ----------
    n_u, n_b, n_r = rev.user_id.nunique(), rev.business_id.nunique(), len(rev)
    summary = pd.DataFrame([
        ("Source", "Yelp Open Dataset (Kaggle)"),
        ("Subset", f"{config.TARGET_CATEGORY}, state = {config.TARGET_STATE}"),
        ("Users", f"{n_u:,}"),
        ("Businesses", f"{n_b:,}"),
        ("Reviews (interactions)", f"{n_r:,}"),
        ("Matrix density", f"{n_r / (n_u * n_b):.2%}" if n_u and n_b else "N/A"),
        ("Avg. reviews per user", f"{n_r / n_u:.1f}" if n_u else "N/A"),
        ("Avg. reviews per business", f"{n_r / n_b:.1f}" if n_b else "N/A"),
        ("Mean star rating", f"{rev.stars.mean():.2f}" if n_r else "N/A"),
        ("Share of liked reviews (>= 4 stars)", f"{(rev.stars >= config.LIKE_THRESHOLD).mean():.1%}" if n_r else "N/A"),
        ("Train / test reviews", f"{len(train):,} / {len(test):,}"),
        ("Min. reviews per user / business", f"{config.MIN_USER_REVIEWS} / {config.MIN_BUSINESS_REVIEWS}"),
    ], columns=["Property", "Value"])
    summary.to_csv(out / "table_dataset_summary.csv", index=False)
    (out / "table_dataset_summary.tex").write_text(summary.to_latex(index=False, escape=True), encoding="utf-8")

    # ---------- Data-quality numbers (for the Dataset / Preprocessing text) ----------
    dq = json.loads((processed_dir / "data_quality.json").read_text(encoding="utf-8"))
    attributes = biz_raw["attributes"]
    missing_attributes = attributes.isna() | attributes.map(lambda value: isinstance(value, str) and value == "null")
    dq.update(
        missing_attributes_share=float(missing_attributes.mean()) if len(biz_raw) else None,
        missing_categories_share=float(biz_raw["categories"].isna().mean()) if len(biz_raw) else None,
    )
    (out / "data_quality.json").write_text(json.dumps(dq, indent=2, allow_nan=False), encoding="utf-8")

    # ---------- Table 2: sample business records ----------
    sample = biz.sort_values("review_count", ascending=False).head(5)[["name", "city", "stars", "categories"]]
    sample["categories"] = sample["categories"].str.slice(0, 45)
    sample.to_csv(out / "table_sample_businesses.csv", index=False)
    (out / "table_sample_businesses.tex").write_text(sample.to_latex(index=False, escape=True), encoding="utf-8")

    # ---------- Figure: rating distribution ----------
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    c = rev.stars.value_counts().sort_index()
    ax.bar(c.index.astype(int).astype(str), c.values / 1000, color=BLUE)
    ax.set_xlabel("Star rating"); ax.set_ylabel("Reviews (thousands)")
    fig.tight_layout(); fig.savefig(out / "fig_rating_distribution.png"); plt.close(fig)

    # ---------- Figure: reviews per user ----------
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.hist(rev.groupby("user_id").size().clip(upper=300), bins=40, color=BLUE)
    ax.set_yscale("log"); ax.set_xlabel("Reviews per user (clipped at 300)"); ax.set_ylabel("Users (log)")
    fig.tight_layout(); fig.savefig(out / "fig_reviews_per_user.png"); plt.close(fig)

    # ---------- Figure: top categories ----------
    cats = (biz["categories"].str.split(", ").explode().value_counts()
            .drop(["Restaurants", "Food"], errors="ignore").head(10)[::-1])
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.barh(cats.index, cats.values, color=BLUE)
    ax.set_xlabel("Number of businesses")
    fig.tight_layout(); fig.savefig(out / "fig_top_categories.png"); plt.close(fig)

    # ---------- Figure + table: performance comparison ----------
    res_path = model_dir / "final_test_results.csv"
    if res_path.exists():
        res = pd.read_csv(res_path)
        res.to_csv(out / "table_results.csv", index=False)
        (out / "table_results.tex").write_text(res.round(4).to_latex(index=False, escape=True), encoding="utf-8")
        metrics = [name for name in res if name.startswith(("Precision@", "Recall@", "MAP@"))]
        labels = {
            "1": "Content", "3": "Content + city", "8": "Text + city", "9": "Hybrid",
            "baseline: global popularity": "Global popularity",
            "baseline: city-constrained popularity": "City popularity",
        }
        short = [labels.get(name, labels.get(name.split(")")[0], name.split(")")[0])) for name in res["model"]]
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        w = 0.26
        for i, m in enumerate(metrics):
            ax.bar([x + i * w for x in range(len(res))], res[m], w, label=m, color=[BLUE, GRAY, ORANGE][i])
        ax.set_xticks([x + w for x in range(len(res))])
        ax.set_xticklabels(short, fontsize=6.5, rotation=25, ha="right")
        ax.set_ylabel("Score"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(out / "fig_performance.png"); plt.close(fig)
    else:
        print("final_test_results.csv not found: run `python experiment.py final` for the results table/figure.")

    # ---------- Figure: system architecture / pipeline ----------
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4)
    boxes = [
        (0.1, 2.6, "Yelp JSON\n(business, review)"), (2.5, 2.6, "Restaurant subset\n(PA restaurants)"),
        (4.9, 2.6, "Clean reviews & filter\nactivity, then build\nmetadata content"), (7.3, 2.6, "Per-user\n80/20 split"),
        (9.7, 2.6, "Review text\n(train only)"),
        (0.1, 0.4, "TF-IDF\nbusiness vectors"), (2.5, 0.4, "User profile\n(star-weighted mean\nof liked items)"),
        (4.9, 0.4, "Cosine similarity\n+ same-city filter"), (7.3, 0.4, "Up to 5 unseen\nrecommendations"),
        (9.7, 0.4, "Evaluation:\nP@5, Recall@5, MAP@5\n+ Streamlit GUI"),
    ]
    for x, y, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.1, 1.2, boxstyle="round,pad=0.05", fc="#e8f1f8", ec=BLUE))
        ax.text(x + 1.05, y + 0.6, t, ha="center", va="center", fontsize=6.5)
    for i in range(4):
        ax.annotate("", xy=(boxes[i + 1][0] - 0.02, 3.2), xytext=(boxes[i][0] + 2.15, 3.2), arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.plot([10.75, 10.75, 1.15], [2.55, 2.1, 2.1], color=GRAY, lw=1)      # elbow connector between rows
    ax.annotate("", xy=(1.15, 1.65), xytext=(1.15, 2.1), arrowprops=dict(arrowstyle="->", color=GRAY))
    for i in range(5, 9):
        ax.annotate("", xy=(boxes[i + 1][0] - 0.02, 1.0), xytext=(boxes[i][0] + 2.15, 1.0), arrowprops=dict(arrowstyle="->", color=GRAY))
    fig.tight_layout(); fig.savefig(out / "fig_pipeline.png"); plt.close(fig)
    print("Done. Files in", out)
    print(json.dumps(dq, indent=2))


if __name__ == "__main__":
    main()
