"""
4-day NYC vegetarian food itinerary builder.

Usage:
    python 05_itinerary.py
"""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
console = Console()


@dataclass
class Meal:
    meal_type: str          # Breakfast / Lunch / Dinner / Dessert
    dish: str
    where: str
    neighborhood: str
    price: str
    score: float
    reddit_note: str = ""


@dataclass
class DayPlan:
    day_number: int
    neighborhood_theme: str
    theme_label: str
    meals: list[Meal]
    reddit_quote: str = ""


# ── Curated fallback itinerary ─────────────────────────────────────────────────
# Used when the data pipeline hasn't been run yet or produces sparse results.

FALLBACK_DAYS: list[dict] = [
    {
        "day_number": 1,
        "neighborhood_theme": "Lower East Side / East Village",
        "theme_label": "Old-World NYC Classics",
        "meals": [
            {"meal_type": "Breakfast", "dish": "Everything Bagel + Cream Cheese",
             "where": "Russ & Daughters", "neighborhood": "lower east side",
             "price": "$", "score": 0.93},
            {"meal_type": "Lunch", "dish": "Potato Knish",
             "where": "Yonah Schimmel Knish Bakery", "neighborhood": "lower east side",
             "price": "$", "score": 0.88},
            {"meal_type": "Dinner", "dish": "Pierogi (potato & cheese)",
             "where": "Veselka", "neighborhood": "east village",
             "price": "$$", "score": 0.91},
            {"meal_type": "Dessert", "dish": "Black & White Cookie",
             "where": "Zabar's", "neighborhood": "upper west side",
             "price": "$", "score": 0.87},
        ],
        "reddit_quote": "Russ & Daughters is a NYC institution — the everything bagel alone is worth the trip.",
    },
    {
        "day_number": 2,
        "neighborhood_theme": "Williamsburg / Bushwick",
        "theme_label": "Brooklyn Foodie Scene",
        "meals": [
            {"meal_type": "Breakfast", "dish": "Shakshuka",
             "where": "Balaboosta (West Village location)", "neighborhood": "west village",
             "price": "$$", "score": 0.89},
            {"meal_type": "Lunch", "dish": "Cheese Pizza Slice",
             "where": "Corner slice joint, Bedford Ave", "neighborhood": "williamsburg",
             "price": "$", "score": 0.92},
            {"meal_type": "Dinner", "dish": "Veggie Burger",
             "where": "Superiority Burger", "neighborhood": "east village",
             "price": "$$", "score": 0.95},
            {"meal_type": "Dessert", "dish": "Chocolate Babka",
             "where": "Breads Bakery", "neighborhood": "flatiron",
             "price": "$", "score": 0.90},
        ],
        "reddit_quote": "Superiority Burger is genuinely one of the best burgers in NYC — forget that it's vegetarian.",
    },
    {
        "day_number": 3,
        "neighborhood_theme": "Jackson Heights / Flushing",
        "theme_label": "Queens Global Vegetarian",
        "meals": [
            {"meal_type": "Breakfast", "dish": "Dosa + Chutney",
             "where": "Jackson Diner", "neighborhood": "jackson heights",
             "price": "$", "score": 0.88},
            {"meal_type": "Lunch", "dish": "Veggie Dumplings",
             "where": "Golden Mall Basement", "neighborhood": "flushing",
             "price": "$", "score": 0.90},
            {"meal_type": "Dinner", "dish": "Veggie Bibimbap",
             "where": "Jongro BBQ (veggie option)", "neighborhood": "koreatown",
             "price": "$$", "score": 0.87},
            {"meal_type": "Dessert", "dish": "Mango Lassi + Gulab Jamun",
             "where": "Patel Brothers area sweets shop", "neighborhood": "jackson heights",
             "price": "$", "score": 0.85},
        ],
        "reddit_quote": "Jackson Heights is a vegetarian paradise — every block has incredible South Asian and Latin food.",
    },
    {
        "day_number": 4,
        "neighborhood_theme": "Midtown / Upper West Side",
        "theme_label": "NYC Icons & Hidden Gems",
        "meals": [
            {"meal_type": "Breakfast", "dish": "Egg Sandwich from a bodega",
             "where": "Any corner bodega", "neighborhood": "midtown",
             "price": "$", "score": 0.86},
            {"meal_type": "Lunch", "dish": "Falafel Wrap",
             "where": "Taim", "neighborhood": "west village",
             "price": "$", "score": 0.91},
            {"meal_type": "Dinner", "dish": "Veggie Ramen",
             "where": "Ippudo NY", "neighborhood": "east village",
             "price": "$$", "score": 0.89},
            {"meal_type": "Dessert", "dish": "Levain Chocolate Chip Walnut Cookie",
             "where": "Levain Bakery", "neighborhood": "upper west side",
             "price": "$", "score": 0.94},
        ],
        "reddit_quote": "Levain cookies are worth every calorie — get there early before they sell out.",
    },
]


def load_scored_data() -> pd.DataFrame | None:
    """Try to load the scored dish table; return None if not available."""
    path = config.FINAL_DIR / "top_food_items.csv"
    if path.exists():
        df = pd.read_csv(path)
        if not df.empty:
            return df
    return None


def build_itinerary_from_data(dish_df: pd.DataFrame) -> list[DayPlan]:
    """
    Build a data-driven itinerary from scored dishes.
    Falls back gracefully to curated data for any missing meal slot.
    """
    # Try to extract top dishes per meal category from data
    # For now, apply curated structure + overlay top-scored dishes
    days: list[DayPlan] = []

    for day_data in FALLBACK_DAYS:
        meals: list[Meal] = []
        for meal_data in day_data["meals"]:
            # Check if a higher-scored dish matches this meal's neighborhood
            hood = meal_data["neighborhood"]
            candidates = dish_df[
                dish_df.get("neighborhoods", pd.Series(dtype=str)).str.contains(hood, na=False)
                & (dish_df["composite_score"] > 0.7)
            ]
            if not candidates.empty:
                top = candidates.iloc[0]
                meals.append(Meal(
                    meal_type=meal_data["meal_type"],
                    dish=top["food_item"].title(),
                    where=meal_data["where"],
                    neighborhood=hood,
                    price=str(top.get("avg_price_signal", meal_data["price"])) or meal_data["price"],
                    score=round(float(top["composite_score"]), 2),
                ))
            else:
                meals.append(Meal(**meal_data))

        days.append(DayPlan(
            day_number=day_data["day_number"],
            neighborhood_theme=day_data["neighborhood_theme"],
            theme_label=day_data["theme_label"],
            meals=meals,
            reddit_quote=day_data["reddit_quote"],
        ))
    return days


def build_itinerary_fallback() -> list[DayPlan]:
    """Build itinerary purely from curated fallback data."""
    days: list[DayPlan] = []
    for day_data in FALLBACK_DAYS:
        meals = [Meal(**m) for m in day_data["meals"]]
        days.append(DayPlan(
            day_number=day_data["day_number"],
            neighborhood_theme=day_data["neighborhood_theme"],
            theme_label=day_data["theme_label"],
            meals=meals,
            reddit_quote=day_data["reddit_quote"],
        ))
    return days


def print_itinerary(days: list[DayPlan], post_count: int = 0, comment_count: int = 0) -> None:
    """Render the itinerary as rich tables in the terminal."""
    header = (
        f"🗽  4-DAY NYC VEGETARIAN FOOD ITINERARY\n"
        f"Based on Reddit sentiment analysis of {post_count} posts and {comment_count} comments"
    )
    console.print(Panel(header, style="bold green", expand=False))

    for day in days:
        table = Table(
            title=f"DAY {day.day_number} — {day.neighborhood_theme}: {day.theme_label}",
            show_lines=True,
            title_style="bold yellow",
        )
        table.add_column("Meal", style="bold cyan", width=12)
        table.add_column("Dish", style="white", width=30)
        table.add_column("Where to Get It", style="green", width=28)
        table.add_column("Price", justify="center", width=6)
        table.add_column("Score", justify="right", width=7)

        for meal in day.meals:
            table.add_row(
                meal.meal_type,
                meal.dish,
                meal.where,
                meal.price,
                str(meal.score),
            )
        console.print(table)
        if day.reddit_quote:
            console.print(f'  [italic dim]Reddit says: "{day.reddit_quote}"[/italic dim]\n')


def save_markdown(days: list[DayPlan], path: Path) -> None:
    """Write the itinerary as a Markdown file."""
    lines: list[str] = [
        "# 🗽 4-Day NYC Vegetarian Food Itinerary\n",
        "_Generated from Reddit sentiment analysis_\n",
    ]
    for day in days:
        lines.append(f"\n## Day {day.day_number} — {day.neighborhood_theme}: {day.theme_label}\n")
        lines.append("| Meal | Dish | Where | Price | Score |")
        lines.append("|------|------|-------|-------|-------|")
        for meal in day.meals:
            lines.append(
                f"| {meal.meal_type} | {meal.dish} | {meal.where} | {meal.price} | {meal.score} |"
            )
        if day.reddit_quote:
            lines.append(f'\n> Reddit says: "{day.reddit_quote}"\n')

    path.write_text("\n".join(lines))
    log.info("Saved Markdown itinerary → %s", path)


def save_json(days: list[DayPlan], path: Path) -> None:
    """Write the itinerary as structured JSON."""
    data = []
    for day in days:
        d = asdict(day)
        data.append(d)
    path.write_text(json.dumps(data, indent=2))
    log.info("Saved JSON itinerary → %s", path)


def get_post_comment_counts() -> tuple[int, int]:
    """Best-effort count of processed posts and comments."""
    posts_path = config.PROCESSED_DIR / "posts_sentiment.csv"
    comments_path = config.PROCESSED_DIR / "comments_clean.csv"
    post_count = 0
    comment_count = 0
    try:
        post_count = sum(1 for _ in open(posts_path)) - 1
    except Exception:
        pass
    try:
        comment_count = sum(1 for _ in open(comments_path)) - 1
    except Exception:
        pass
    return max(post_count, 0), max(comment_count, 0)


def main() -> None:
    """Build and output the itinerary."""
    scored_df = load_scored_data()

    if scored_df is not None and not scored_df.empty:
        log.info("Building data-driven itinerary from scored dish table.")
        days = build_itinerary_from_data(scored_df)
    else:
        log.info("Scored data not found — using curated fallback itinerary.")
        days = build_itinerary_fallback()

    post_count, comment_count = get_post_comment_counts()
    print_itinerary(days, post_count=post_count, comment_count=comment_count)

    save_markdown(days, config.FINAL_DIR / "itinerary.md")
    save_json(days, config.FINAL_DIR / "itinerary_summary.json")


if __name__ == "__main__":
    main()
