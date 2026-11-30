"""Generate tables and figures for the IEEE report.
Run after run_pipeline.py and `python experiment.py final`:   python report_assets.py
Outputs go to report_assets/ (PNG figures + CSV/LaTeX tables).
"""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import config

OUT = config.ROOT / "report_assets"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})
BLUE, GRAY, ORANGE = "#2a6f97", "#8d99ae", "#e07a5f"

biz = pd.read_parquet(config.PROCESSED_DIR / "business.parquet")
rev_raw = pd.read_parquet(config.PROCESSED_DIR / "reviews_raw.parquet")
biz_raw = pd.read_parquet(config.PROCESSED_DIR / "business_raw.parquet")
rev = pd.read_parquet(config.PROCESSED_DIR / "reviews.parquet")
train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")

# ---------- Table 1: dataset summary ----------
n_u, n_b, n_r = rev.user_id.nunique(), rev.business_id.nunique(), len(rev)
summary = pd.DataFrame([
    ("Source", "Yelp Open Dataset (Kaggle)"),
    ("Subset", f"{config.TARGET_CATEGORY}, state = {config.TARGET_STATE}"),
    ("Users", f"{n_u:,}"),
    ("Businesses", f"{n_b:,}"),
    ("Reviews (interactions)", f"{n_r:,}"),
    ("Matrix density", f"{n_r / (n_u * n_b):.2%}"),
    ("Avg. reviews per user", f"{n_r / n_u:.1f}"),
    ("Avg. reviews per business", f"{n_r / n_b:.1f}"),
    ("Mean star rating", f"{rev.stars.mean():.2f}"),
    ("Share of liked reviews (>= 4 stars)", f"{(rev.stars >= config.LIKE_THRESHOLD).mean():.1%}"),
    ("Train / test reviews", f"{len(train):,} / {len(test):,}"),
    ("Min. reviews per user / business", f"{config.MIN_USER_REVIEWS} / {config.MIN_BUSINESS_REVIEWS}"),
], columns=["Property", "Value"])
summary.to_csv(OUT / "table_dataset_summary.csv", index=False)
(OUT / "table_dataset_summary.tex").write_text(summary.to_latex(index=False, escape=True))

# ---------- Data-quality numbers (for the Dataset / Preprocessing text) ----------
dq = {
    "businesses_after_filter": len(biz_raw),
    "duplicate_user_business_reviews_removed": int(len(rev_raw) - len(rev)),
    "missing_attributes_share": float(biz_raw["attributes"].isna().mean()),
    "missing_categories_share": float(biz_raw["categories"].isna().mean()),
    "missing_stars_in_reviews": int(rev_raw["stars"].isna().sum()),
}
(OUT / "data_quality.json").write_text(json.dumps(dq, indent=2))

# ---------- Table 2: sample business records ----------
sample = biz.sort_values("review_count", ascending=False).head(5)[["name", "city", "stars", "categories"]]
sample["categories"] = sample["categories"].str.slice(0, 45)
sample.to_csv(OUT / "table_sample_businesses.csv", index=False)
(OUT / "table_sample_businesses.tex").write_text(sample.to_latex(index=False, escape=True))

# ---------- Figure: rating distribution ----------
fig, ax = plt.subplots(figsize=(3.4, 2.4))
c = rev.stars.value_counts().sort_index()
ax.bar(c.index.astype(int).astype(str), c.values / 1000, color=BLUE)
ax.set_xlabel("Star rating"); ax.set_ylabel("Reviews (thousands)")
fig.tight_layout(); fig.savefig(OUT / "fig_rating_distribution.png"); plt.close(fig)

# ---------- Figure: reviews per user ----------
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.hist(rev.groupby("user_id").size().clip(upper=300), bins=40, color=BLUE)
ax.set_yscale("log"); ax.set_xlabel("Reviews per user (clipped at 300)"); ax.set_ylabel("Users (log)")
fig.tight_layout(); fig.savefig(OUT / "fig_reviews_per_user.png"); plt.close(fig)

# ---------- Figure: top categories ----------
cats = (biz["categories"].str.split(", ").explode().value_counts()
        .drop(["Restaurants", "Food"], errors="ignore").head(10)[::-1])
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.barh(cats.index, cats.values, color=BLUE)
ax.set_xlabel("Number of businesses")
fig.tight_layout(); fig.savefig(OUT / "fig_top_categories.png"); plt.close(fig)

# ---------- Figure + table: performance comparison ----------
res_path = config.MODEL_DIR / "final_test_results.csv"
if res_path.exists():
    res = pd.read_csv(res_path)
    res.to_csv(OUT / "table_results.csv", index=False)
    (OUT / "table_results.tex").write_text(res.round(4).to_latex(index=False, escape=True))
    metrics = ["Precision@5", "Recall@5", "MAP@5"]
    LABELS = {"1": "Content", "3": "Content\n+ city", "8": "Main\nmodel",
              "9": "Hybrid\nmodel", "baseline": "Top-5\npopular"}
    short = res["model"].apply(lambda m: LABELS.get(m.split(")")[0] if ")" in m else m.split(":")[0], m[:18]))
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    w = 0.26
    for i, m in enumerate(metrics):
        ax.bar([x + i * w for x in range(len(res))], res[m], w, label=m, color=[BLUE, GRAY, ORANGE][i])
    ax.set_xticks([x + w for x in range(len(res))])
    ax.set_xticklabels(short, fontsize=6.5)
    ax.set_ylabel("Score"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT / "fig_performance.png"); plt.close(fig)
else:
    print("final_test_results.csv not found: run `python experiment.py final` for the results table/figure.")

# ---------- Figure: system architecture / pipeline ----------
fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4)
boxes = [
    (0.1, 2.6, "Yelp JSON\n(business, review)"), (2.5, 2.6, "Subset & filter\n(PA restaurants,\nactive users)"),
    (4.9, 2.6, "Preprocessing\n(clean text, attributes\n-> content field)"), (7.3, 2.6, "Per-user\n80/20 split"),
    (9.7, 2.6, "Review text\n(train only)"),
    (0.1, 0.4, "TF-IDF\nbusiness vectors"), (2.5, 0.4, "User profile\n(star-weighted mean\nof liked items)"),
    (4.9, 0.4, "Cosine similarity\n+ same-city filter"), (7.3, 0.4, "Top-5 unseen\nrecommendations"),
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
fig.tight_layout(); fig.savefig(OUT / "fig_pipeline.png"); plt.close(fig)
print("Done. Files in", OUT)
print(json.dumps(dq, indent=2))
