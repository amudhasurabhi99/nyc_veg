"""
Reddit scraper for NYC food recommendations.

Usage:
    python 01_scrape.py
    python 01_scrape.py --dry-run   # use cached data if available
"""

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import praw
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

import config

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
console = Console()

load_dotenv()


# ── Mock data generator ───────────────────────────────────────────────────────

def _make_mock_posts() -> list[dict[str, Any]]:
    """Return a small dataset of synthetic posts for dry-run / CI testing."""
    templates = [
        ("Best vegetarian spots in NYC?", "Tried Superiority Burger and loved it. Any other recs?"),
        ("Hidden gem falafel in Brooklyn", "Found an amazing falafel cart in Flatbush — so cheap and delicious!"),
        ("NYC bagels are unbeatable", "Had an everything bagel with cream cheese from Russ & Daughters. Life changing."),
        ("Veggie ramen in the East Village", "Ippudo has a decent vegetarian broth option. Anyone tried Momofuku's veggie ramen?"),
        ("Best cheesecake in NYC", "Junior's is the classic but I also love the one at Eileen's Special Cheesecake in Nolita."),
        ("Shakshuka brunch spots?", "Taim and Balaboosta both do great shakshuka. Highly recommend for weekend brunch."),
        ("NYC pizza slice — cheese pizza is king", "Corner slice joints in Williamsburg have the best cheese slices for $3."),
        ("Knish recommendations", "Yonah Schimmel on Houston Street is the OG knish spot. Potato knish is perfection."),
        ("Koreatown bibimbap", "Jongro BBQ has a great stone pot bibimbap that can be made vegetarian."),
        ("Pierogi spots in NYC", "Veselka in the East Village has incredible pierogi — potato and cheese are the best."),
        ("Babka from Breads Bakery is incredible", "The chocolate babka is life-changing. Worth every dollar."),
        ("Jackson Heights food crawl — vegetarian paradise", "Jackson Heights has amazing chaat, dosas, and veggie curries."),
        ("Halal cart veggie platter", "The veggie platter at 53rd & 6th cart is legitimately amazing for $7."),
        ("Levain cookies — worth the hype?", "Yes! The chocolate chip walnut is my favorite. Get there early."),
        ("Black and white cookies from William Greenberg", "Soft, perfectly balanced. The best black and whites in NYC."),
        ("Veggie dumplings in Flushing", "Golden Mall basement in Flushing has incredible veggie dumplings for $5."),
        ("Latkes at Russ & Daughters Cafe", "Crispy, perfectly seasoned. Get them with applesauce and sour cream."),
        ("Cronut from Dominique Ansel", "Still worth the queue. Cronut is genuinely unique."),
        ("Egg sandwich from a NYC bodega", "Nothing beats a perfectly scrambled egg sandwich from a Bushwick bodega at 7am."),
        ("NYC pretzel carts — underrated", "Hot pretzel with mustard outside Central Park is peak NYC street food."),
    ]
    mock_posts = []
    for idx, (title, body) in enumerate(templates):
        mock_posts.append({
            "post_id": f"mock_{idx:04d}",
            "subreddit": config.SUBREDDITS[idx % len(config.SUBREDDITS)],
            "title": title,
            "selftext": body,
            "score": 50 + idx * 7,
            "upvote_ratio": 0.92,
            "num_comments": 15 + idx,
            "created_utc": datetime(2024, 6, 1, tzinfo=timezone.utc).timestamp(),
            "url": f"https://reddit.com/r/nycfood/mock_{idx}",
            "flair": "Restaurant",
        })
    return mock_posts


def _make_mock_comments(posts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return synthetic comments matching mock posts."""
    comment_templates = [
        "Totally agree, this place is amazing!",
        "Been here twice this month. The vegetarian options are fantastic.",
        "Great recommendation! The prices are very reasonable too.",
        "I went last week and loved it. Will definitely go back.",
        "Underrated gem — everyone should try this.",
    ]
    comments = []
    for post in posts:
        for i, body in enumerate(comment_templates):
            comments.append({
                "comment_id": f"{post['post_id']}_c{i}",
                "post_id": post["post_id"],
                "body": body,
                "score": 10 + i * 3,
                "created_utc": post["created_utc"],
                "author": f"user_{i}",
            })
    return comments


# ── Reddit auth ───────────────────────────────────────────────────────────────

def get_reddit_client() -> praw.Reddit | None:
    """Initialise and return a PRAW Reddit instance, or None on failure."""
    import os
    client_id = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")
    user_agent = os.getenv("REDDIT_USER_AGENT", "nyc_food_bot/1.0")

    if not client_id or client_id == "your_client_id":
        log.warning("Reddit credentials not set — will fall back to mock data.")
        return None

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        # Lightweight call to verify credentials
        _ = reddit.user.me()
        log.info("Authenticated with Reddit API.")
        return reddit
    except Exception as exc:
        log.warning("Reddit auth failed (%s) — falling back to mock data.", exc)
        return None


# ── Scraping helpers ──────────────────────────────────────────────────────────

def _fetch_with_backoff(call, retries: int = 5, base_delay: float = 2.0) -> Any:
    """Call `call()` with exponential backoff on rate-limit errors."""
    for attempt in range(retries):
        try:
            return call()
        except Exception as exc:
            if attempt == retries - 1:
                raise
            delay = base_delay * (2 ** attempt)
            log.warning("Request failed (%s). Retrying in %.1fs…", exc, delay)
            time.sleep(delay)


def scrape_subreddit(
    reddit: praw.Reddit,
    subreddit_name: str,
    query: str,
    limit: int = config.POSTS_PER_QUERY,
) -> tuple[list[dict], list[dict]]:
    """Scrape posts + top comments for a single subreddit/query combo."""
    posts: list[dict] = []
    comments: list[dict] = []
    seen_ids: set[str] = set()

    sub = reddit.subreddit(subreddit_name)

    for sort in ("hot", "top", "new"):
        try:
            if sort == "top":
                results = _fetch_with_backoff(
                    lambda: list(sub.search(query, sort=sort, time_filter="all", limit=limit))
                )
            else:
                results = _fetch_with_backoff(
                    lambda: list(sub.search(query, sort=sort, limit=limit))
                )
        except Exception as exc:
            log.warning("Skipping r/%s / '%s' / %s: %s", subreddit_name, query, sort, exc)
            continue

        for post in results:
            if post.id in seen_ids:
                continue
            seen_ids.add(post.id)

            posts.append({
                "post_id": post.id,
                "subreddit": subreddit_name,
                "title": post.title,
                "selftext": post.selftext,
                "score": post.score,
                "upvote_ratio": post.upvote_ratio,
                "num_comments": post.num_comments,
                "created_utc": post.created_utc,
                "url": post.url,
                "flair": post.link_flair_text,
            })

            # Top comments
            try:
                post.comments.replace_more(limit=0)
                sorted_comments = sorted(
                    post.comments.list(),
                    key=lambda c: getattr(c, "score", 0),
                    reverse=True,
                )[:config.TOP_COMMENTS_PER_POST]
                for c in sorted_comments:
                    comments.append({
                        "comment_id": c.id,
                        "post_id": post.id,
                        "body": c.body,
                        "score": c.score,
                        "created_utc": c.created_utc,
                        "author": str(c.author),
                    })
            except Exception as exc:
                log.debug("Could not fetch comments for %s: %s", post.id, exc)

    return posts, comments


# ── Main ──────────────────────────────────────────────────────────────────────

def main(dry_run: bool = False) -> None:
    """Orchestrate scraping across all subreddits and queries."""
    posts_path = config.RAW_DIR / "posts_raw.json"
    comments_path = config.RAW_DIR / "comments_raw.json"

    if dry_run and posts_path.exists() and comments_path.exists():
        log.info("--dry-run: using cached data from %s", config.RAW_DIR)
        return

    reddit = get_reddit_client()

    if reddit is None:
        log.info("Generating mock data for pipeline testing.")
        all_posts = _make_mock_posts()
        all_comments = _make_mock_comments(all_posts)
    else:
        # ── Resume from checkpoint if one exists ──────────────────────────────
        checkpoint_posts = config.RAW_DIR / "checkpoint_posts.json"
        checkpoint_comments = config.RAW_DIR / "checkpoint_comments.json"
        checkpoint_done = config.RAW_DIR / "checkpoint_done.json"

        if checkpoint_posts.exists() and checkpoint_comments.exists():
            all_posts = json.loads(checkpoint_posts.read_text())
            all_comments = json.loads(checkpoint_comments.read_text())
            cp_meta = json.loads(checkpoint_done.read_text()) if checkpoint_done.exists() else {}
            done_subreddits: set[str] = set(cp_meta.get("done_subreddits", []))
            done_queries: set[str] = set(cp_meta.get("done_queries", []))
            log.info("Resuming from checkpoint: %d posts, %d comments, done subs: %s",
                     len(all_posts), len(all_comments), done_subreddits)
        else:
            all_posts: list[dict] = []
            all_comments: list[dict] = []
            done_subreddits: set[str] = set()
            done_queries: set[str] = set()

        seen_post_ids: set[str] = {p["post_id"] for p in all_posts}
        per_sub_counts: dict[str, dict[str, int]] = {}

        for subreddit_name in config.SUBREDDITS:
            if subreddit_name in done_subreddits:
                log.info("Skipping r/%s (already checkpointed).", subreddit_name)
                continue

            sub_posts = 0
            sub_comments = 0
            for query in config.SEARCH_QUERIES:
                query_key = f"{subreddit_name}::{query}"
                if query_key in done_queries:
                    log.info("Skipping r/%s — '%s' (already done).", subreddit_name, query)
                    continue
                log.info("Scraping r/%s — '%s'", subreddit_name, query)
                posts, comments = scrape_subreddit(reddit, subreddit_name, query)
                for p in posts:
                    if p["post_id"] not in seen_post_ids:
                        seen_post_ids.add(p["post_id"])
                        all_posts.append(p)
                        sub_posts += 1
                all_comments.extend(comments)
                sub_comments += len(comments)
                time.sleep(0.5)  # polite delay

                # ── Checkpoint after every query ──────────────────────────────
                done_queries.add(query_key)
                checkpoint_posts.write_text(json.dumps(all_posts, indent=2))
                checkpoint_comments.write_text(json.dumps(all_comments, indent=2))
                checkpoint_done.write_text(json.dumps({
                    "done_subreddits": list(done_subreddits),
                    "done_queries": list(done_queries),
                }))
                log.info("💾 Checkpoint: %d posts after r/%s / '%s'", len(all_posts), subreddit_name, query)

            per_sub_counts[subreddit_name] = {"posts": sub_posts, "comments": sub_comments}

            # ── Checkpoint after each subreddit ───────────────────────────────
            done_subreddits.add(subreddit_name)
            checkpoint_posts.write_text(json.dumps(all_posts, indent=2))
            checkpoint_comments.write_text(json.dumps(all_comments, indent=2))
            checkpoint_done.write_text(json.dumps({"done_subreddits": list(done_subreddits), "done_queries": []}))
            log.info("✅ Checkpoint saved after r/%s — %d posts total.", subreddit_name, len(all_posts))

        # Summary table
        table = Table(title="Scraping Summary", show_lines=True)
        table.add_column("Subreddit", style="cyan")
        table.add_column("Posts", justify="right")
        table.add_column("Comments", justify="right")
        for sub, counts in per_sub_counts.items():
            table.add_row(f"r/{sub}", str(counts["posts"]), str(counts["comments"]))
        table.add_row(
            "[bold]TOTAL[/bold]",
            f"[bold]{len(all_posts)}[/bold]",
            f"[bold]{len(all_comments)}[/bold]",
        )
        console.print(table)

        # Clean up checkpoints once fully done
        for cp in (checkpoint_posts, checkpoint_comments, checkpoint_done):
            cp.unlink(missing_ok=True)

    posts_path.write_text(json.dumps(all_posts, indent=2))
    comments_path.write_text(json.dumps(all_comments, indent=2))
    log.info("Saved %d posts → %s", len(all_posts), posts_path)
    log.info("Saved %d comments → %s", len(all_comments), comments_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape Reddit for NYC food posts.")
    parser.add_argument("--dry-run", action="store_true", help="Use cached data if available.")
    args = parser.parse_args()
    main(dry_run=args.dry_run)
