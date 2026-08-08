"""
Data cleaning pipeline for NYC food posts.

Usage:
    python 02_clean.py
"""

import json
import logging
import re
from pathlib import Path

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

# ── Regex patterns ────────────────────────────────────────────────────────────

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"&[a-zA-Z]+;|&#\d+;")
_MD_RE = re.compile(r"[*~`#>|_\\]|\[([^\]]+)\]\([^)]+\)")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F9FF"
    "\U00002600-\U000027BF"
    "]+",
    flags=re.UNICODE,
)
_WS_RE = re.compile(r"\s+")

# Quoted names: "Russ & Daughters", 'Superiority Burger'
_QUOTED_NAME_RE = re.compile(r'["\']([A-Z][^"\']{2,40})["\']')
# Capitalized multi-word noun phrases (e.g. "Levain Bakery", "Junior's Cheesecake")
_CAP_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?: [A-Z&][a-z\']+){1,4})\b")
# Price signals
_PRICE_DOLLAR_RE = re.compile(r"\$\d+(?:\.\d{2})?")
_PRICE_TIER_RE = re.compile(r"\$\$\$\$|\$\$\$|\$\$|\$")

# NYC food landmarks (hard-coded anchors to boost extraction)
NYC_LANDMARKS = [
    "Russ & Daughters", "Zabar's", "Katz's Deli", "Veselka",
    "Superiority Burger", "Yonah Schimmel", "Junior's", "Eileen's",
    "Breads Bakery", "Levain Bakery", "Dominique Ansel", "Ippudo",
    "Momofuku", "Taim", "Balaboosta", "Dimes", "Dirt Candy",
    "Golden Mall", "Xi'an Famous Foods", "Spice Symphony",
    "Hangawi", "Franchia", "Peacefood", "Candle 79", "By Chloe",
    "Van Leeuwen", "Soft Swerve", "Morgenstern's",
]


def clean_text(text: str) -> str:
    """Remove noise from raw Reddit text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _MD_RE.sub(r"\1", text)
    text = _EMOJI_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def has_vegetarian_keyword(text: str) -> bool:
    """Return True if the text contains at least one vegetarian keyword."""
    for kw in config.VEGETARIAN_KEYWORDS:
        if kw in text:
            return True
    return False


def has_meat_only(text: str) -> bool:
    """Return True if the text only has meat keywords and no vegetarian ones."""
    has_meat = any(kw in text for kw in config.MEAT_KEYWORDS)
    has_veg = has_vegetarian_keyword(text)
    return has_meat and not has_veg


def extract_food_mentions(text: str) -> list[str]:
    """Extract food/restaurant mentions from cleaned text."""
    mentions: list[str] = []

    # Landmark anchors (case-insensitive match on original)
    for landmark in NYC_LANDMARKS:
        if landmark.lower() in text:
            mentions.append(landmark)

    # Iconic vegetarian dishes
    for dish in config.ICONIC_VEG_DISHES:
        if dish.lower() in text:
            mentions.append(dish)

    # Quoted names (run on *original* mixed-case text not available here;
    # we stored cleaned text so just search lower-cased keywords)
    for match in _QUOTED_NAME_RE.findall(text):
        mentions.append(match.strip())

    return list(dict.fromkeys(mentions))  # deduplicate preserving order


def extract_neighborhoods(text: str) -> list[str]:
    """Extract NYC neighborhood names from text."""
    found = []
    for hood in config.NYC_NEIGHBORHOODS:
        if hood in text:
            found.append(hood)
    return found


def extract_price_signal(text: str) -> str:
    """Return the most prominent price signal found in text."""
    tier = _PRICE_TIER_RE.findall(text)
    if tier:
        # Return the most common tier
        return max(set(tier), key=tier.count)
    amounts = _PRICE_DOLLAR_RE.findall(text)
    if amounts:
        return amounts[0]
    return ""


# ── Main pipeline ─────────────────────────────────────────────────────────────

def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw JSON files into DataFrames."""
    posts_path = config.RAW_DIR / "posts_raw.json"
    comments_path = config.RAW_DIR / "comments_raw.json"

    if not posts_path.exists():
        raise FileNotFoundError(
            f"{posts_path} not found. Run 01_scrape.py first."
        )

    posts = pd.DataFrame(json.loads(posts_path.read_text()))
    comments = pd.DataFrame(json.loads(comments_path.read_text()))
    return posts, comments


def build_comments_map(comments: pd.DataFrame) -> dict[str, str]:
    """Aggregate comment bodies per post_id."""
    if comments.empty or "post_id" not in comments.columns:
        return {}
    agg = (
        comments.groupby("post_id")["body"]
        .apply(lambda texts: " ".join(str(t) for t in texts))
        .to_dict()
    )
    return agg


def clean_posts(posts: pd.DataFrame, comments_map: dict[str, str]) -> pd.DataFrame:
    """Apply the full cleaning pipeline to the posts DataFrame."""
    raw_count = len(posts)

    # Dedup by post_id
    posts = posts.drop_duplicates(subset="post_id").reset_index(drop=True)
    dedup_count = len(posts)

    # Score filter
    posts = posts[posts["score"] >= config.MIN_POST_SCORE].reset_index(drop=True)
    score_count = len(posts)

    # Clean text
    posts["clean_title"] = posts["title"].apply(clean_text)
    posts["clean_selftext"] = posts["selftext"].fillna("").apply(clean_text)
    posts["full_text"] = posts["clean_title"] + " " + posts["clean_selftext"]
    posts["comments_text"] = posts["post_id"].map(
        lambda pid: clean_text(comments_map.get(pid, ""))
    )

    # Min length filter
    posts = posts[
        posts["full_text"].str.len() >= config.MIN_TEXT_LENGTH
    ].reset_index(drop=True)

    # Vegetarian filter
    posts["has_veg_keyword"] = (
        posts["full_text"].apply(has_vegetarian_keyword)
        | posts["comments_text"].apply(has_vegetarian_keyword)
    )
    posts["meat_only"] = posts["full_text"].apply(has_meat_only)
    posts = posts[
        posts["has_veg_keyword"] & ~posts["meat_only"]
    ].reset_index(drop=True)
    veg_count = len(posts)

    # Feature engineering
    posts["dish_mentions"] = posts["full_text"].apply(extract_food_mentions)
    posts["neighborhood"] = posts["full_text"].apply(extract_neighborhoods)
    posts["price_signal"] = posts["full_text"].apply(extract_price_signal)
    posts["created_dt"] = pd.to_datetime(posts["created_utc"], unit="s", utc=True)

    # Drop helper columns
    posts = posts.drop(columns=["has_veg_keyword", "meat_only"])

    # Report
    table = Table(title="Cleaning Report", show_lines=True)
    table.add_column("Stage", style="cyan")
    table.add_column("Count", justify="right")
    for stage, count in [
        ("Raw posts", raw_count),
        ("After dedup", dedup_count),
        ("After score filter", score_count),
        ("After veg filter", veg_count),
    ]:
        table.add_row(stage, str(count))
    console.print(table)

    return posts


def clean_comments(comments: pd.DataFrame) -> pd.DataFrame:
    """Minimal cleaning pass on comments."""
    if comments.empty:
        return comments
    comments = comments.drop_duplicates(subset="comment_id").reset_index(drop=True)
    comments["body_clean"] = comments["body"].fillna("").apply(clean_text)
    comments = comments[
        comments["body_clean"].str.len() >= config.MIN_TEXT_LENGTH
    ].reset_index(drop=True)
    comments["created_dt"] = pd.to_datetime(
        comments["created_utc"], unit="s", utc=True
    )
    return comments


def main() -> None:
    """Run the full cleaning pipeline."""
    log.info("Loading raw data…")
    posts_raw, comments_raw = load_raw_data()
    log.info("Loaded %d posts and %d comments.", len(posts_raw), len(comments_raw))

    comments_map = build_comments_map(comments_raw)
    posts_clean = clean_posts(posts_raw, comments_map)
    comments_clean = clean_comments(comments_raw)

    out_posts = config.PROCESSED_DIR / "posts_clean.csv"
    out_comments = config.PROCESSED_DIR / "comments_clean.csv"

    posts_clean.to_csv(out_posts, index=False)
    comments_clean.to_csv(out_comments, index=False)

    log.info("Saved %d clean posts → %s", len(posts_clean), out_posts)
    log.info("Saved %d clean comments → %s", len(comments_clean), out_comments)


if __name__ == "__main__":
    main()
