"""
Aggregation and scoring of NYC food data.

Usage:
    python 04_analyze.py
"""

import ast
import logging
from collections import Counter

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
console = Console()


def safe_parse_list(val: object) -> list[str]:
    """Parse a stringified list or return an empty list."""
    if isinstance(val, list):
        return val
    if not isinstance(val, str) or not val.strip():
        return []
    try:
        result = ast.literal_eval(val)
        return result if isinstance(result, list) else []
    except Exception:
        return []


def normalize_series(s: pd.Series) -> pd.Series:
    """Min-max normalize to [0, 1]."""
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)


def build_dish_table(posts: pd.DataFrame) -> pd.DataFrame:
    """Compute composite score for every food/dish mention."""
    records: list[dict] = []

    for _, row in posts.iterrows():
        for dish in safe_parse_list(row["dish_mentions"]):
            records.append({
                "food_item": dish.lower().strip(),
                "sentiment_score": row.get("final_sentiment_score", 0.0),
                "post_score": row.get("score", 0),
                "upvote_ratio": row.get("upvote_ratio", 0.5),
                "num_comments": row.get("num_comments", 0),
                "neighborhood": safe_parse_list(row.get("neighborhood", [])),
                "price_signal": row.get("price_signal", ""),
            })

    if not records:
        log.warning("No dish mentions found — returning empty table.")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["food_item"] = df["food_item"].str.strip()

    agg = (
        df.groupby("food_item")
        .agg(
            mention_count=("sentiment_score", "count"),
            avg_sentiment_score=("sentiment_score", "mean"),
            avg_post_score=("post_score", "mean"),
            avg_upvote_ratio=("upvote_ratio", "mean"),
            avg_num_comments=("num_comments", "mean"),
        )
        .reset_index()
    )

    # Neighborhoods: concatenate lists per dish
    hood_map = df.groupby("food_item")["neighborhood"].apply(
        lambda lists: list({h for sublist in lists for h in sublist})
    )
    agg["neighborhoods"] = agg["food_item"].map(hood_map).apply(
        lambda x: ", ".join(x[:3]) if isinstance(x, list) else ""
    )

    # Price signal: most common non-empty value
    price_map = (
        df[df["price_signal"] != ""]
        .groupby("food_item")["price_signal"]
        .agg(lambda x: x.value_counts().index[0] if len(x.value_counts()) else "")
    )
    agg["avg_price_signal"] = agg["food_item"].map(price_map).fillna("")

    # Normalise for composite score
    agg["mention_count_norm"] = normalize_series(agg["mention_count"])
    agg["post_score_norm"] = normalize_series(agg["avg_post_score"])
    agg["comment_engagement_rate"] = normalize_series(agg["avg_num_comments"])

    weights = config.SCORE_WEIGHTS
    agg["composite_score"] = (
        agg["mention_count_norm"] * weights["mention_count"]
        + agg["avg_sentiment_score"].clip(-1, 1).add(1).div(2) * weights["avg_sentiment_score"]
        + agg["post_score_norm"] * weights["avg_post_score_normalized"]
        + agg["avg_upvote_ratio"] * weights["avg_upvote_ratio"]
        + agg["comment_engagement_rate"] * weights["comment_engagement_rate"]
    )

    # Tag dishes that are inherently vegetarian
    iconic_lower = {d.lower() for d in config.ICONIC_VEG_DISHES}
    agg["vegetarian_confirmed"] = agg["food_item"].apply(
        lambda x: any(icon in x or x in icon for icon in iconic_lower)
    )

    return agg.sort_values("composite_score", ascending=False).reset_index(drop=True)


def build_neighborhood_table(posts: pd.DataFrame) -> pd.DataFrame:
    """Top neighborhoods for vegetarian food."""
    records = []
    for _, row in posts.iterrows():
        for hood in safe_parse_list(row.get("neighborhood", [])):
            records.append({
                "neighborhood": hood,
                "sentiment_score": row.get("final_sentiment_score", 0.0),
                "dish_mentions": safe_parse_list(row.get("dish_mentions", [])),
            })

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    agg = (
        df.groupby("neighborhood")
        .agg(
            mention_count=("sentiment_score", "count"),
            avg_sentiment=("sentiment_score", "mean"),
        )
        .reset_index()
    )

    # Top 3 dishes per neighborhood
    top_dish_map = (
        df.groupby("neighborhood")["dish_mentions"]
        .apply(lambda lists: Counter(d for sub in lists for d in sub).most_common(3))
    )
    agg["top_3_dishes"] = agg["neighborhood"].map(top_dish_map).apply(
        lambda x: ", ".join(d for d, _ in x) if x else ""
    )

    return agg.sort_values("mention_count", ascending=False).head(20).reset_index(drop=True)


def build_sentiment_by_subreddit(posts: pd.DataFrame) -> pd.DataFrame:
    """Sentiment breakdown per subreddit."""
    rows = []
    for sub, grp in posts.groupby("subreddit"):
        total = len(grp)
        label_counts = grp["sentiment_label"].value_counts()
        dish_counts: Counter = Counter(
            d for row_dishes in grp["dish_mentions"].apply(safe_parse_list) for d in row_dishes
        )
        top_dish = dish_counts.most_common(1)[0][0] if dish_counts else ""
        rows.append({
            "subreddit": f"r/{sub}",
            "total_posts": total,
            "pct_positive": label_counts.get("POSITIVE", 0) / total * 100,
            "pct_neutral": label_counts.get("NEUTRAL", 0) / total * 100,
            "pct_negative": label_counts.get("NEGATIVE", 0) / total * 100,
            "top_dish": top_dish,
        })
    return pd.DataFrame(rows)


def build_iconic_veg_dishes(dish_table: pd.DataFrame) -> pd.DataFrame:
    """Filter dish table to only iconic vegetarian NYC dishes."""
    iconic_lower = [d.lower() for d in config.ICONIC_VEG_DISHES]
    mask = dish_table["food_item"].apply(
        lambda x: any(icon in x or x in icon for icon in iconic_lower)
    )
    return dish_table[mask].reset_index(drop=True)


def build_restaurant_table(posts: pd.DataFrame) -> pd.DataFrame:
    """Score restaurant name mentions."""
    from importlib.util import spec_from_file_location, module_from_spec
    import pathlib
    _spec = spec_from_file_location("clean_module", pathlib.Path(__file__).parent / "02_clean.py")
    _mod = module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    NYC_LANDMARKS = _mod.NYC_LANDMARKS

    records = []
    for _, row in posts.iterrows():
        for lm in NYC_LANDMARKS:
            if lm.lower() in str(row.get("full_text", "")):
                records.append({
                    "restaurant_name": lm,
                    "sentiment_score": row.get("final_sentiment_score", 0.0),
                    "neighborhood": safe_parse_list(row.get("neighborhood", [])),
                    "price_signal": row.get("price_signal", ""),
                })

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    agg = (
        df.groupby("restaurant_name")
        .agg(
            mention_count=("sentiment_score", "count"),
            avg_sentiment=("sentiment_score", "mean"),
        )
        .reset_index()
    )

    hood_map = df.groupby("restaurant_name")["neighborhood"].apply(
        lambda lists: list({h for sub in lists for h in sub})
    )
    agg["neighborhood"] = agg["restaurant_name"].map(hood_map).apply(
        lambda x: ", ".join(x[:2]) if isinstance(x, list) else ""
    )

    price_map = (
        df[df["price_signal"] != ""]
        .groupby("restaurant_name")["price_signal"]
        .agg(lambda x: x.value_counts().index[0] if len(x.value_counts()) else "")
    )
    agg["price_signal"] = agg["restaurant_name"].map(price_map).fillna("")

    # Vegetarian-friendly score = normalised avg_sentiment * 0.6 + mention_count_norm * 0.4
    agg["mention_count_norm"] = normalize_series(agg["mention_count"])
    agg["veg_friendly_score"] = (
        agg["avg_sentiment"].add(1).div(2) * 0.6 + agg["mention_count_norm"] * 0.4
    )

    return agg.drop(columns="mention_count_norm").sort_values(
        "veg_friendly_score", ascending=False
    ).reset_index(drop=True)


def print_rich_table(df: pd.DataFrame, title: str, max_rows: int = 30) -> None:
    """Render a DataFrame as a Rich table in the terminal."""
    table = Table(title=title, show_lines=True)
    for col in df.columns:
        table.add_column(str(col), style="cyan" if col == df.columns[0] else "white")
    for _, row in df.head(max_rows).iterrows():
        table.add_row(*[str(round(v, 4)) if isinstance(v, float) else str(v) for v in row])
    console.print(table)


def main() -> None:
    """Run aggregation and produce output tables."""
    sent_path = config.PROCESSED_DIR / "posts_sentiment.csv"
    if not sent_path.exists():
        raise FileNotFoundError(f"{sent_path} not found. Run 03_sentiment.py first.")

    posts = pd.read_csv(sent_path)
    # Fill missing columns gracefully
    for col in ("dish_mentions", "neighborhood", "sentiment_label", "final_sentiment_score"):
        if col not in posts.columns:
            posts[col] = "" if col in ("dish_mentions", "neighborhood", "sentiment_label") else 0.0

    log.info("Building dish table…")
    dish_table = build_dish_table(posts)

    log.info("Building neighborhood table…")
    hood_table = build_neighborhood_table(posts)

    log.info("Building subreddit sentiment table…")
    sub_table = build_sentiment_by_subreddit(posts)

    log.info("Building iconic dish table…")
    iconic_table = build_iconic_veg_dishes(dish_table)

    log.info("Building restaurant table…")
    try:
        rest_table = build_restaurant_table(posts)
    except Exception as exc:
        log.warning("Restaurant table failed: %s", exc)
        rest_table = pd.DataFrame()

    # Save
    for df, name in [
        (dish_table.head(30), "top_food_items.csv"),
        (hood_table, "top_neighborhoods.csv"),
        (sub_table, "sentiment_by_subreddit.csv"),
        (iconic_table, "iconic_veg_dishes.csv"),
        (rest_table, "restaurant_mentions.csv"),
    ]:
        path = config.FINAL_DIR / name
        df.to_csv(path, index=False)
        log.info("Saved → %s", path)

    # Print highlights
    if not dish_table.empty:
        cols = ["food_item", "mention_count", "avg_sentiment_score", "composite_score",
                "vegetarian_confirmed", "neighborhoods", "avg_price_signal"]
        print_rich_table(dish_table[[c for c in cols if c in dish_table.columns]].head(30),
                         "Top 30 Food Items")

    if not hood_table.empty:
        print_rich_table(hood_table, "Top 20 Neighborhoods for Vegetarian Food")

    if not sub_table.empty:
        print_rich_table(sub_table, "Sentiment by Subreddit")

    if not iconic_table.empty:
        print_rich_table(iconic_table.head(20), "Iconic NYC Vegetarian Dishes Ranked")


if __name__ == "__main__":
    main()
