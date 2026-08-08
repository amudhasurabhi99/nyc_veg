"""Generate all visualizations and open them."""

import ast
import json
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

import config

sns.set_theme(style="whitegrid", palette="muted")
OUT = config.FINAL_DIR

# ── Load data ─────────────────────────────────────────────────────────────────
posts     = pd.read_csv(config.PROCESSED_DIR / "posts_sentiment.csv")
dishes    = pd.read_csv(OUT / "top_food_items.csv")
hoods     = pd.read_csv(OUT / "top_neighborhoods.csv")
subs      = pd.read_csv(OUT / "sentiment_by_subreddit.csv")
restaurants = pd.read_csv(OUT / "restaurant_mentions.csv")

def safe_parse(v):
    try:
        return ast.literal_eval(v) if isinstance(v, str) else (v if isinstance(v, list) else [])
    except:
        return []

# ── 1. Top 20 Dishes — horizontal bar chart ───────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 8))
top20 = dishes.head(20).copy()
colors = ["#2ecc71" if s > 0.2 else "#e74c3c" if s < -0.2 else "#f39c12"
          for s in top20["avg_sentiment_score"]]
bars = ax.barh(top20["food_item"].str.title(), top20["composite_score"], color=colors, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Composite Score", fontsize=12)
ax.set_title("🍕 Top 20 NYC Vegetarian Food Items\n(coloured by sentiment: green=positive, orange=neutral)", fontsize=14, fontweight="bold")
ax.invert_yaxis()
for bar, val in zip(bars, top20["composite_score"]):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "01_top_dishes.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Chart 1 saved")

# ── 2. Sentiment pie chart ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 7))
counts = posts["sentiment_label"].value_counts()
colors_pie = ["#2ecc71", "#95a5a6", "#e74c3c"]
wedges, texts, autotexts = ax.pie(
    counts.values, labels=counts.index, colors=colors_pie,
    autopct="%1.1f%%", startangle=140, pctdistance=0.82,
    wedgeprops=dict(linewidth=2, edgecolor="white")
)
for t in autotexts:
    t.set_fontsize(13)
    t.set_fontweight("bold")
ax.set_title("Overall Sentiment Distribution\nacross 2,258 vegetarian posts", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT / "02_sentiment_pie.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Chart 2 saved")

# ── 3. Sentiment by subreddit — grouped bar ───────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
x = range(len(subs))
w = 0.28
b1 = ax.bar([i - w for i in x], subs["pct_positive"], width=w, label="Positive", color="#2ecc71")
b2 = ax.bar(x,                  subs["pct_neutral"],  width=w, label="Neutral",  color="#95a5a6")
b3 = ax.bar([i + w for i in x], subs["pct_negative"], width=w, label="Negative", color="#e74c3c")
ax.set_xticks(list(x))
ax.set_xticklabels(subs["subreddit"], rotation=20, ha="right", fontsize=11)
ax.set_ylabel("% of Posts", fontsize=12)
ax.set_title("Sentiment by Subreddit", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig(OUT / "03_sentiment_by_subreddit.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Chart 3 saved")

# ── 4. Top restaurants — lollipop chart ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))
rest = restaurants.head(15).copy()
rest = rest.sort_values("veg_friendly_score")
ax.hlines(rest["restaurant_name"], 0, rest["veg_friendly_score"], color="#bdc3c7", linewidth=2)
ax.plot(rest["veg_friendly_score"], rest["restaurant_name"], "o",
        color="#27ae60", markersize=10, zorder=5)
for _, row in rest.iterrows():
    ax.text(row["veg_friendly_score"] + 0.005, row["restaurant_name"],
            f'{row["veg_friendly_score"]:.2f}', va="center", fontsize=9)
ax.set_xlabel("Vegetarian-Friendly Score", fontsize=12)
ax.set_title("🌿 Top NYC Vegetarian-Friendly Restaurants\n(based on Reddit mentions + sentiment)", fontsize=14, fontweight="bold")
ax.set_xlim(0, 1.0)
plt.tight_layout()
plt.savefig(OUT / "04_top_restaurants.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Chart 4 saved")

# ── 5. Top neighborhoods — bubble chart ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6))
top_hoods = hoods.head(15).copy()
scatter = ax.scatter(
    range(len(top_hoods)),
    top_hoods["avg_sentiment"],
    s=top_hoods["mention_count"] * 8,
    c=top_hoods["avg_sentiment"],
    cmap="RdYlGn", vmin=-0.3, vmax=0.5,
    edgecolors="white", linewidth=1.5, alpha=0.85
)
ax.set_xticks(range(len(top_hoods)))
ax.set_xticklabels(top_hoods["neighborhood"].str.title(), rotation=30, ha="right", fontsize=10)
ax.set_ylabel("Avg Sentiment Score", fontsize=12)
ax.set_title("🗺️ Top NYC Neighborhoods for Vegetarian Food\n(bubble size = number of mentions)", fontsize=14, fontweight="bold")
ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.colorbar(scatter, ax=ax, label="Sentiment")
plt.tight_layout()
plt.savefig(OUT / "05_neighborhoods_bubble.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Chart 5 saved")

# ── 6. Word cloud ──────────────────────────────────────────────────────────────
try:
    from wordcloud import WordCloud, STOPWORDS
    pos_posts = posts[posts["sentiment_label"] == "POSITIVE"]
    text = " ".join(pos_posts["full_text"].fillna("").tolist())
    stopwords = set(STOPWORDS) | {
        "nyc", "new", "york", "city", "place", "really", "get", "go", "one",
        "like", "good", "great", "best", "would", "also", "even", "much",
        "well", "https", "reddit", "food", "restaurant", "eat", "try", "time",
        "know", "think", "want", "www", "com", "amp", "gt", "ve", "re"
    }
    wc = WordCloud(
        width=1400, height=700, background_color="white",
        stopwords=stopwords, colormap="Set2", max_words=180,
        prefer_horizontal=0.85
    ).generate(text)
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("💬 Word Cloud — Positive NYC Vegetarian Reddit Posts", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "06_wordcloud.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅ Chart 6 saved")
except ImportError:
    print("⚠️  wordcloud not installed — skipping")

# ── 7. Mention count vs sentiment scatter ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))
top_dishes = dishes.head(30).copy()
sc = ax.scatter(
    top_dishes["mention_count"],
    top_dishes["avg_sentiment_score"],
    s=top_dishes["composite_score"] * 300,
    c=top_dishes["composite_score"],
    cmap="YlGn", edgecolors="#2c3e50", linewidth=0.8, alpha=0.85
)
for _, row in top_dishes.iterrows():
    ax.annotate(
        row["food_item"].title(),
        (row["mention_count"], row["avg_sentiment_score"]),
        textcoords="offset points", xytext=(6, 4), fontsize=8
    )
ax.set_xlabel("Number of Reddit Mentions", fontsize=12)
ax.set_ylabel("Avg Sentiment Score", fontsize=12)
ax.set_title("Mention Count vs Sentiment — Top 30 Dishes\n(bubble size = composite score)", fontsize=14, fontweight="bold")
ax.axhline(0.2, color="#2ecc71", linestyle="--", linewidth=1, label="Positive threshold")
ax.axhline(-0.2, color="#e74c3c", linestyle="--", linewidth=1, label="Negative threshold")
ax.legend(fontsize=10)
plt.colorbar(sc, ax=ax, label="Composite Score")
plt.tight_layout()
plt.savefig(OUT / "07_mentions_vs_sentiment.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Chart 7 saved")

# ── 8. Folium map ─────────────────────────────────────────────────────────────
try:
    import folium
    HOOD_COORDS = {
        "lower east side": (40.7151, -73.9847), "les": (40.7151, -73.9847),
        "east village": (40.7265, -73.9815), "west village": (40.7359, -74.0046),
        "williamsburg": (40.7081, -73.9571), "bushwick": (40.6942, -73.9212),
        "jackson heights": (40.7557, -73.8834), "flushing": (40.7675, -73.8330),
        "koreatown": (40.7488, -73.9880), "chinatown": (40.7158, -73.9970),
        "harlem": (40.8116, -73.9465), "astoria": (40.7721, -73.9301),
        "park slope": (40.6710, -73.9814), "upper west side": (40.7870, -73.9754),
        "uws": (40.7870, -73.9754), "midtown": (40.7549, -73.9840),
        "chelsea": (40.7465, -74.0014), "soho": (40.7243, -74.0018),
        "flatiron": (40.7410, -73.9897), "carroll gardens": (40.6801, -73.9997),
        "red hook": (40.6749, -74.0077), "sunset park": (40.6462, -74.0042),
        "flatbush": (40.6501, -73.9496), "ues": (40.7736, -73.9566),
        "upper east side": (40.7736, -73.9566), "lic": (40.7447, -73.9485),
        "long island city": (40.7447, -73.9485), "crown heights": (40.6694, -73.9422),
        "bedford-stuyvesant": (40.6872, -73.9418), "bed-stuy": (40.6872, -73.9418),
        "nolita": (40.7230, -73.9963), "tribeca": (40.7163, -74.0086),
        "little italy": (40.7191, -73.9973), "gramercy": (40.7382, -73.9822),
    }
    m = folium.Map(location=[40.7282, -73.9542], zoom_start=12, tiles="CartoDB positron")
    for _, row in hoods.iterrows():
        hood = row["neighborhood"].lower()
        if hood in HOOD_COORDS:
            lat, lon = HOOD_COORDS[hood]
            score = row.get("avg_sentiment", 0)
            color = "#27ae60" if score > 0.2 else "#e74c3c" if score < -0.2 else "#f39c12"
            folium.CircleMarker(
                location=[lat, lon],
                radius=6 + min(row.get("mention_count", 1) * 0.4, 20),
                color=color, fill=True, fill_color=color, fill_opacity=0.75,
                popup=folium.Popup(
                    f"<b>{row['neighborhood'].title()}</b><br>"
                    f"Mentions: {row.get('mention_count','')}<br>"
                    f"Avg Sentiment: {score:.2f}<br>"
                    f"Top dishes: {row.get('top_3_dishes','')}",
                    max_width=260
                )
            ).add_to(m)
    map_path = str(OUT / "08_neighborhood_map.html")
    m.save(map_path)
    print(f"✅ Interactive map saved → {map_path}")
except ImportError:
    print("⚠️  folium not installed — skipping map")

print("\n🎉 All visualizations saved to:", OUT)
