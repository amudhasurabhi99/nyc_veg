# 🗽 NYC Vegetarian Food Itinerary

A data pipeline that scrapes NYC food subreddits, runs sentiment analysis, and generates a 4-day vegetarian-friendly NYC itinerary ranked by a composite Reddit score.

---

## Project Overview

Reddit is one of the best sources of authentic, crowd-sourced food recommendations. This project:

1. **Scrapes** r/FoodNYC, r/nycfood, r/AskNYC and 5 other subreddits using PRAW
2. **Cleans** the data — deduplicates, filters noise, extracts dish/neighborhood/price signals
3. **Analyses sentiment** with a VADER + RoBERTa ensemble (social-media-tuned models)
4. **Scores** every food item using a composite formula (mentions, sentiment, engagement)
5. **Builds** a 4-day itinerary prioritising iconic vegetarian NYC dishes

Vegetarian-friendly means eggs and dairy are fine — not vegan-only.

---

## Setup

### 1. Clone and install dependencies

```bash
cd nyc_food_itinerary
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get Reddit API credentials

1. Go to [reddit.com/prefs/apps](https://www.reddit.com/prefs/apps)
2. Click **create another app…**
3. Select **script**
4. Note your `client_id` (under the app name) and `client_secret`

### 3. Configure credentials

```bash
cp .env.example .env
# Edit .env and fill in your client_id, client_secret
```

---

## Running the Pipeline

Run scripts in order:

```bash
python 01_scrape.py          # Scrape Reddit (or --dry-run to use cached)
python 02_clean.py           # Clean and filter posts
python 03_sentiment.py       # VADER + RoBERTa sentiment analysis
python 04_analyze.py         # Score food items, produce tables
python 05_itinerary.py       # Generate 4-day itinerary
```

Or run the full end-to-end notebook:

```bash
jupyter notebook notebooks/full_analysis.ipynb
```

---

## Output Files

| File | Description |
|------|-------------|
| `data/raw/posts_raw.json` | Raw scraped Reddit posts |
| `data/raw/comments_raw.json` | Raw top comments per post |
| `data/processed/posts_clean.csv` | Cleaned posts with extracted features |
| `data/processed/comments_clean.csv` | Cleaned comments |
| `data/processed/posts_sentiment.csv` | Posts with VADER + RoBERTa scores |
| `data/final/top_food_items.csv` | Top 30 food items by composite score |
| `data/final/top_neighborhoods.csv` | Top 20 neighborhoods for vegetarian food |
| `data/final/sentiment_by_subreddit.csv` | Sentiment breakdown per subreddit |
| `data/final/iconic_veg_dishes.csv` | Iconic NYC vegetarian dishes ranked |
| `data/final/restaurant_mentions.csv` | Restaurant mentions with veg-friendly score |
| `data/final/itinerary.md` | 4-day itinerary in Markdown |
| `data/final/itinerary_summary.json` | Structured JSON itinerary |
| `data/final/neighborhood_map.html` | Interactive Folium map |
| `data/final/top_dishes_bar.png` | Bar chart — top dishes by score |
| `data/final/sentiment_pie.png` | Pie chart — sentiment distribution |
| `data/final/wordcloud.png` | Word cloud from positive posts |
| `data/final/sentiment_heatmap.png` | Heatmap: subreddit × neighborhood |

### CSV Schemas

**posts_clean.csv** — `post_id, subreddit, title, selftext, score, upvote_ratio, num_comments, created_utc, url, flair, clean_title, clean_selftext, full_text, comments_text, dish_mentions, neighborhood, price_signal, created_dt`

**posts_sentiment.csv** — all columns above plus `vader_compound, vader_pos, vader_neu, vader_neg, roberta_label, roberta_confidence, final_sentiment_score, sentiment_label`

**top_food_items.csv** — `food_item, mention_count, avg_sentiment_score, avg_post_score, avg_upvote_ratio, avg_num_comments, neighborhoods, avg_price_signal, composite_score, vegetarian_confirmed`

---

## Vegetarian Filtering Methodology

Posts are **kept** if `full_text` OR `comments_text` contains any vegetarian keyword (e.g. *vegetarian, bagel, falafel, cheese, egg, latke*).

Posts are **dropped** only if they contain meat keywords AND zero vegetarian keywords — intentionally permissive so posts mentioning a dish's vegetarian option alongside meat options are retained.

The curated `ICONIC_VEG_DISHES` list in `config.py` acts as a hard anchor: these dishes are always flagged `vegetarian_confirmed = True` regardless of surrounding context.

---

## Sentiment Ensemble

| Model | Weight | Why |
|-------|--------|-----|
| VADER | 40% | Tuned for internet slang and short social media text |
| `cardiffnlp/twitter-roberta-base-sentiment` | 60% | Better on longer context; trained on tweets |

`final_sentiment_score = VADER_compound × 0.4 + RoBERTa_confidence × direction × 0.6`

Where `direction` is +1 (POSITIVE), 0 (NEUTRAL), or −1 (NEGATIVE).

---

## Composite Dish Score

```
composite_score =
  mention_count_normalised      × 0.30
  + avg_sentiment (0–1 scaled)  × 0.25
  + post_score_normalised        × 0.20
  + avg_upvote_ratio             × 0.15
  + comment_engagement_rate      × 0.10
```

---

## Sample Output

_Screenshots placeholder — add images after running the pipeline._

```
DAY 1 — Lower East Side: Old-World NYC Classics
┌─────────────┬──────────────────────────────┬─────────────────────┬───────┬───────┐
│ Meal        │ Dish                         │ Where               │ Price │ Score │
├─────────────┼──────────────────────────────┼─────────────────────┼───────┼───────┤
│ Breakfast   │ Everything Bagel + Cream ... │ Russ & Daughters    │ $     │ 0.93  │
│ Lunch       │ Potato Knish                 │ Yonah Schimmel      │ $     │ 0.88  │
│ Dinner      │ Pierogi (potato & cheese)    │ Veselka             │ $$    │ 0.91  │
│ Dessert     │ Black & White Cookie         │ Zabar's             │ $     │ 0.87  │
└─────────────┴──────────────────────────────┴─────────────────────┴───────┴───────┘
```
