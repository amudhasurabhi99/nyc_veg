"""Central configuration for the NYC vegetarian food itinerary project."""

from pathlib import Path

# ── Directory layout ──────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FINAL_DIR = DATA_DIR / "final"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

for _d in (RAW_DIR, PROCESSED_DIR, FINAL_DIR, NOTEBOOKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Reddit API ─────────────────────────────────────────────────────────────────
SUBREDDITS: list[str] = [
    "FoodNYC",
    "nycfood",
    "AskNYC",
    "nyc",
    "vegetarian",
    "vegrecipes",
    "FoodInNYC",
    "newyorkcity",
]

SEARCH_QUERIES: list[str] = [
    "best food NYC vegetarian",
    "must try NYC food",
    "iconic NYC dish",
    "NYC hidden gem restaurant",
    "vegetarian friendly NYC",
    "NYC bagel pizza falafel",
    "NYC restaurant recommendation",
]

POSTS_PER_QUERY: int = 100
TOP_COMMENTS_PER_POST: int = 20

# ── Vegetarian keyword whitelist ──────────────────────────────────────────────
VEGETARIAN_KEYWORDS: list[str] = [
    "vegetarian", "veggie", "meatless", "plant-based", "no meat",
    "egg", "cheese", "dairy", "falafel", "bagel", "pizza", "halal cart",
    "knish", "babka", "black and white cookie", "pierogi", "latke",
    "shakshuka", "ramen", "bibimbap", "pho", "dumpling", "pretzel",
    "cheesecake", "cannoli", "cream cheese", "lox", "blintze",
    "matzo", "challah", "rugelach", "naan", "paneer",
]

# ── Meat exclusion keywords ────────────────────────────────────────────────────
MEAT_KEYWORDS: list[str] = [
    "beef", "chicken", "pork", "bacon", "steak", "lamb", "turkey",
    "seafood", "lobster", "shrimp", "sausage", "pepperoni", "prosciutto",
    "veal", "duck", "brisket", "pastrami", "salami", "chorizo",
]

# ── NYC neighborhoods ─────────────────────────────────────────────────────────
NYC_NEIGHBORHOODS: list[str] = [
    "greenwich village", "flushing", "astoria", "crown heights",
    "hell's kitchen", "les", "lower east side", "ues", "upper east side",
    "uws", "upper west side", "williamsburg", "bushwick", "jackson heights",
    "bay ridge", "chinatown", "little italy", "koreatown", "harlem",
    "midtown", "financial district", "dumbo", "park slope", "chelsea",
    "east village", "west village", "soho", "tribeca", "nolita",
    "flatiron", "gramercy", "murray hill", "kips bay", "fordham",
    "bedford-stuyvesant", "bedstuy", "bed-stuy", "prospect heights",
    "carroll gardens", "cobble hill", "boerum hill", "red hook",
    "sunset park", "borough park", "flatbush", "bensonhurst",
    "brighton beach", "coney island", "ridgewood", "sunnyside",
    "long island city", "lic", "woodside", "elmhurst", "corona",
    "forest hills", "fresh meadows", "bayside", "flushing meadows",
]

# ── Canonical vegetarian NYC dishes ───────────────────────────────────────────
ICONIC_VEG_DISHES: list[str] = [
    "bagel", "bagel with cream cheese", "everything bagel",
    "nyc pizza", "cheese pizza", "slice", "knish", "black and white cookie",
    "babka", "cheesecake", "ny cheesecake", "halal cart veggie",
    "falafel", "egg sandwich", "bacon egg and cheese",
    "latke", "shakshuka", "pierogi", "ramen", "veggie ramen",
    "bibimbap", "veggie dumplings", "pretzel", "cannoli",
    "rainbow bagel", "cronut", "levain cookie", "rugelach",
    "blintze", "challah french toast", "egg cream", "black and white",
]

# ── Scoring weights ────────────────────────────────────────────────────────────
SCORE_WEIGHTS: dict[str, float] = {
    "mention_count": 0.30,
    "avg_sentiment_score": 0.25,
    "avg_post_score_normalized": 0.20,
    "avg_upvote_ratio": 0.15,
    "comment_engagement_rate": 0.10,
}

# ── Sentiment ensemble weights ────────────────────────────────────────────────
VADER_WEIGHT: float = 0.40
ROBERTA_WEIGHT: float = 0.60
SENTIMENT_POS_THRESHOLD: float = 0.20
SENTIMENT_NEG_THRESHOLD: float = -0.20

# ── Post filtering thresholds ─────────────────────────────────────────────────
MIN_POST_SCORE: int = 2
MIN_TEXT_LENGTH: int = 20
