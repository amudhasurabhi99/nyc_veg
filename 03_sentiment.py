"""
Sentiment analysis using VADER + RoBERTa ensemble.

Usage:
    python 03_sentiment.py
"""

import ast
import logging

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

ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"


def run_vader(texts: pd.Series) -> pd.DataFrame:
    """Return VADER scores for each text in the series."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    rows = []
    for text in texts:
        scores = analyzer.polarity_scores(str(text)[:5000])
        rows.append({
            "vader_compound": scores["compound"],
            "vader_pos": scores["pos"],
            "vader_neu": scores["neu"],
            "vader_neg": scores["neg"],
        })
    return pd.DataFrame(rows, index=texts.index)


def run_roberta(texts: pd.Series) -> pd.DataFrame:
    """Return RoBERTa sentiment labels and confidence scores."""
    try:
        from transformers import pipeline as hf_pipeline

        log.info("Loading RoBERTa model '%s' (first run downloads ~500 MB)…", ROBERTA_MODEL)
        sentiment_pipe = hf_pipeline(
            "sentiment-analysis",
            model=ROBERTA_MODEL,
            tokenizer=ROBERTA_MODEL,
            truncation=True,
            max_length=512,
        )
        rows = []
        batch = [str(t)[:1500] for t in texts]
        results = sentiment_pipe(batch, batch_size=16)
        label_map = {"LABEL_0": "NEGATIVE", "LABEL_1": "NEUTRAL", "LABEL_2": "POSITIVE"}
        for res in results:
            label = label_map.get(res["label"], res["label"])
            rows.append({"roberta_label": label, "roberta_confidence": res["score"]})
        return pd.DataFrame(rows, index=texts.index)
    except Exception as exc:
        log.warning("RoBERTa failed (%s) — substituting neutral scores.", exc)
        return pd.DataFrame(
            {"roberta_label": "NEUTRAL", "roberta_confidence": 0.5},
            index=texts.index,
        )


def compute_ensemble(df: pd.DataFrame) -> pd.Series:
    """Compute final_sentiment_score from VADER + RoBERTa outputs."""
    direction_map = {"POSITIVE": 1.0, "NEUTRAL": 0.0, "NEGATIVE": -1.0}
    direction = df["roberta_label"].map(direction_map).fillna(0.0)
    return (
        df["vader_compound"] * config.VADER_WEIGHT
        + df["roberta_confidence"] * direction * config.ROBERTA_WEIGHT
    )


def bin_sentiment(score: float) -> str:
    if score > config.SENTIMENT_POS_THRESHOLD:
        return "POSITIVE"
    if score < config.SENTIMENT_NEG_THRESHOLD:
        return "NEGATIVE"
    return "NEUTRAL"


def main() -> None:
    """Run sentiment analysis and save enriched CSV."""
    posts_path = config.PROCESSED_DIR / "posts_clean.csv"
    if not posts_path.exists():
        raise FileNotFoundError(f"{posts_path} not found. Run 02_clean.py first.")

    posts = pd.read_csv(posts_path)
    log.info("Running VADER on %d posts…", len(posts))
    vader_df = run_vader(posts["full_text"])

    log.info("Running RoBERTa on %d posts…", len(posts))
    roberta_df = run_roberta(posts["full_text"])

    posts = pd.concat([posts, vader_df, roberta_df], axis=1)
    posts["final_sentiment_score"] = compute_ensemble(posts)
    posts["sentiment_label"] = posts["final_sentiment_score"].apply(bin_sentiment)

    # Distribution table
    table = Table(title="Sentiment Distribution by Subreddit", show_lines=True)
    table.add_column("Subreddit", style="cyan")
    table.add_column("Posts", justify="right")
    table.add_column("Positive %", justify="right")
    table.add_column("Neutral %", justify="right")
    table.add_column("Negative %", justify="right")

    for sub, grp in posts.groupby("subreddit"):
        total = len(grp)
        pct = grp["sentiment_label"].value_counts(normalize=True).mul(100)
        table.add_row(
            f"r/{sub}",
            str(total),
            f"{pct.get('POSITIVE', 0):.1f}%",
            f"{pct.get('NEUTRAL', 0):.1f}%",
            f"{pct.get('NEGATIVE', 0):.1f}%",
        )
    console.print(table)

    out = config.PROCESSED_DIR / "posts_sentiment.csv"
    posts.to_csv(out, index=False)
    log.info("Saved sentiment-enriched data → %s", out)


if __name__ == "__main__":
    main()
