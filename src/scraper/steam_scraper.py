"""
Steam Review Scraper for Dota 2 (AppID: 570)
Extracts reviews, author steamid, permalinks, playtimes, recommendation status, and social feedback.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.parse
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SteamScraper")

DOTA2_APP_ID = 570
BASE_STEAM_REVIEW_URL = f"https://store.steampowered.com/ajaxappreviews/{DOTA2_APP_ID}"


def build_steam_review_url(steam_id: str, app_id: int = DOTA2_APP_ID) -> str:
    """Construct the official Steam Community permalink for a user's review."""
    cleaned = str(steam_id or "").strip()
    if not cleaned:
        return ""
    return f"https://steamcommunity.com/profiles/{cleaned}/recommended/{app_id}/"


@dataclass
class SteamReviewItem:
    recommendation_id: str
    language: str
    review_text: str
    voted_up: bool
    votes_up: int
    votes_funny: int
    weighted_vote_score: float
    comment_count: int
    playtime_forever_hours: float
    playtime_at_review_hours: float
    timestamp_created: int
    author_steamid: str = ""
    author_name: str = ""
    review_url: str = ""


class SteamReviewScraper:
    def __init__(self, app_id: int = DOTA2_APP_ID, timeout: int = 15):
        self.app_id = app_id
        self.base_url = f"https://store.steampowered.com/ajaxappreviews/{self.app_id}"
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json, text/javascript, */*; q=0.01",
            }
        )

    def fetch_batch(
        self,
        cursor: str = "*",
        language: str = "all",
        filter_type: str = "recent",
        num_per_page: int = 100,
    ) -> Dict[str, Any]:
        """Fetch a single page of reviews using cursor-based pagination."""
        params = {
            "json": 1,
            "filter": filter_type,
            "language": language,
            "review_type": "all",
            "purchase_type": "all",
            "num_per_page": num_per_page,
            "cursor": cursor,
        }
        url = f"{self.base_url}?{urllib.parse.urlencode(params)}"
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def scrape_dota2_reviews(
        self,
        target_count: int = 4000,
        languages: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ) -> List[SteamReviewItem]:
        """Scrapes target_count reviews across selected languages and filter types."""
        if languages is None:
            languages = ["english", "indonesian", "all"]

        all_collected: List[SteamReviewItem] = []
        seen_ids = set()

        if save_path and os.path.exists(save_path):
            try:
                with open(save_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                    for item in existing:
                        seen_ids.add(str(item.get("recommendation_id")))
                        all_collected.append(SteamReviewItem(**item))
                logger.info("Loaded %d existing reviews from %s", len(all_collected), save_path)
            except Exception as e:
                logger.warning("Could not read existing raw data: %s", e)

        for lang in languages:
            if len(all_collected) >= target_count:
                break

            for filter_type in ["recent", "all"]:
                if len(all_collected) >= target_count:
                    break

                logger.info(
                    "Starting scrape for language: '%s' (Filter: %s, Current Total: %d, Target: %d)",
                    lang, filter_type, len(all_collected), target_count
                )
                cursor = "*"
                retries = 0

                while len(all_collected) < target_count and retries < 3:
                    try:
                        data = self.fetch_batch(cursor=cursor, language=lang, filter_type=filter_type, num_per_page=100)
                    except Exception as exc:
                        logger.warning("Failed to fetch batch for lang '%s' with cursor '%s': %s", lang, cursor, exc)
                        retries += 1
                        time.sleep(1.5)
                        continue

                    if data.get("success") != 1:
                        logger.warning("Steam API returned success != 1: %s", data)
                        break

                    reviews = data.get("reviews", [])
                    if not reviews:
                        logger.info("No more reviews returned for lang: '%s', filter: '%s'", lang, filter_type)
                        break

                    new_added = 0
                    for r in reviews:
                        rec_id = str(r.get("recommendationid", ""))
                        if rec_id in seen_ids:
                            continue
                        seen_ids.add(rec_id)

                        text = (r.get("review") or "").strip()
                        if len(text) < 5:
                            continue

                        author = r.get("author", {})
                        steam_id = str(author.get("steamid", "")).strip()
                        author_name = str(author.get("personaname", "")).strip()
                        playtime_forever_min = float(author.get("playtime_forever", 0))
                        playtime_at_review_min = float(author.get("playtime_at_review", 0))

                        item = SteamReviewItem(
                            recommendation_id=rec_id,
                            language=str(r.get("language", lang)),
                            review_text=text,
                            voted_up=bool(r.get("voted_up", False)),
                            votes_up=int(r.get("votes_up", 0)),
                            votes_funny=int(r.get("votes_funny", 0)),
                            weighted_vote_score=float(r.get("weighted_vote_score", 0.0)),
                            comment_count=int(r.get("comment_count", 0)),
                            playtime_forever_hours=round(playtime_forever_min / 60.0, 2),
                            playtime_at_review_hours=round(playtime_at_review_min / 60.0, 2),
                            timestamp_created=int(r.get("timestamp_created", 0)),
                            author_steamid=steam_id,
                            author_name=author_name,
                            review_url=build_steam_review_url(steam_id, self.app_id),
                        )
                        all_collected.append(item)
                        new_added += 1

                    new_cursor = data.get("cursor")
                    if not new_cursor or new_cursor == cursor or new_added == 0:
                        logger.info("Cursor reached end or no new unique items added.")
                        break
                    cursor = new_cursor
                    logger.info("Total unique reviews scraped so far: %d / %d", len(all_collected), target_count)
                    time.sleep(0.3)

                logger.info(
                    "Language: %s, Filter: %s | Total unique so far: %d / %d",
                    lang,
                    filter_type,
                    len(all_collected),
                    target_count,
                )
                time.sleep(0.3)

        logger.info("Finished scraping Dota 2 reviews. Total unique reviews: %d", len(all_collected))

        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump([asdict(item) for item in all_collected], f, ensure_ascii=False, indent=2)
            logger.info("Saved raw scraped reviews to %s", save_path)

        return all_collected


if __name__ == "__main__":
    scraper = SteamReviewScraper(app_id=DOTA2_APP_ID)
    output_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data",
        "raw",
        "dota2_reviews_raw.json",
    )
    scraper.scrape_dota2_reviews(target_count=4000, save_path=output_file)
