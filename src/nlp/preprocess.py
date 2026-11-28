"""
Text Preprocessing, Lexicon-Guided Labeling, and Feature Engineering
for Dota 2 Steam Community Reviews.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Tuple
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("NLPPreprocess")

# Steam BBCode and ASCII art regex
BBCODE_REGEX = re.compile(r"\[/?(b|i|u|h1|h2|h3|quote|code|table|tr|th|td|list|\*|previewfield|url)[^\]]*\]", re.IGNORECASE)
URL_REGEX = re.compile(r"https?://\S+|www\.\S+")
EMOJI_PUNCT_REGEX = re.compile(r"[\r\n\t]+")
MULTIPLE_SPACES = re.compile(r"\s+")

# Gamer & Toxicity Lexicons (EN & ID)
TOXIC_KEYWORDS = {
    "toxic", "cancer", "trash", "garbage", "uninstall", "kys", "ruined", "idiot", "idiots",
    "feeder", "feeding", "grief", "griefer", "griefing", "smurf", "smurfing", "smurfs",
    "report", "reported", "abuse", "abusive", "harass", "harassment", "flame", "flaming",
    "hate", "worst community", "dogwater", "waste of time", "mental illness", "depression",
    "goblok", "anjing", "babi", "tolol", "bocah", "sampah", "beban", "autis", "kontol",
    "bacot", "rusak", "cacat", "bego", "kampret", "tutor dek", "retard", "moron", "scum"
}

CIVIL_KEYWORDS = {
    "friendly", "helpful", "fun", "great game", "cooperative", "nice team", "wholesome",
    "recommend", "enjoyable", "masterpiece", "strategy", "teamwork", "supportive", "guide",
    "seru", "keren", "bagus", "menghibur", "mantap", "kompak", "belajar", "membantu"
}

NEWBIE_HOSTILE_KEYWORDS = {
    "don't play", "dont play", "unforgiving", "steep learning curve", "brutal for beginners",
    "punishing", "ruined by smurfs", "impossible for new", "gatekeep", "gatekeeping",
    "bully new", "flamed for being new", "no tutorial", "toxic to newbies", "kill yourself",
    "jangan main", "susah pemula", "banyak smurf", "dibully", "ga ramah pemula", "dihujat",
    "makin stres", "pemula mending skip", "keras banget", "dihina"
}

NEWBIE_WELCOMING_KEYWORDS = {
    "beginner friendly", "easy to learn with bots", "play co-op", "good tutorial", "helpful guide",
    "patient community", "great for beginners", "ramah pemula", "bisa belajar santai", "ada bot",
    "komunitas bantu", "diajarin"
}


def clean_review_text(text: str) -> str:
    """Strip Steam formatting, URLs, excessive punctuation, and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    # Strip BBCode
    text = BBCODE_REGEX.sub(" ", text)
    # Strip URLs
    text = URL_REGEX.sub(" ", text)
    # Normalize line breaks and tabs
    text = EMOJI_PUNCT_REGEX.sub(" ", text)
    # Remove ASCII box-drawing characters and weird copypasta symbols
    text = re.sub(r"[─│┌┐└┘├┤┬┴┼═║╔╗╚╝╠╣╦╩╬█▀▄■░▒▓]+", " ", text)
    # Normalize multiple whitespaces
    text = MULTIPLE_SPACES.sub(" ", text).strip()
    return text


def assign_lexicon_labels(text: str, voted_up: bool, playtime_hours: float) -> Tuple[int, int, str]:
    """
    Assigns:
    1. toxicity_label: 1 (Toxic) vs 0 (Civil)
    2. beginner_label: -1 (Hostile) vs 0 (Neutral) vs 1 (Welcoming)
    3. sentiment_aspect: 'positive' | 'negative' | 'mixed'
    """
    lower = text.lower()
    tokens = set(re.findall(r"\b[a-z0-9_'-]+\b", lower))

    toxic_hits = sum(1 for kw in TOXIC_KEYWORDS if kw in lower)
    civil_hits = sum(1 for kw in CIVIL_KEYWORDS if kw in lower)
    hostile_hits = sum(1 for kw in NEWBIE_HOSTILE_KEYWORDS if kw in lower)
    welcoming_hits = sum(1 for kw in NEWBIE_WELCOMING_KEYWORDS if kw in lower)

    # Toxicity decision rule
    if toxic_hits >= 2 or (toxic_hits >= 1 and not voted_up):
        toxicity_label = 1
    elif civil_hits >= 2 and toxic_hits == 0:
        toxicity_label = 0
    elif not voted_up and ("worst" in lower or "hate" in lower or "trash" in lower or "bad" in lower):
        toxicity_label = 1
    elif voted_up and toxic_hits == 0:
        toxicity_label = 0
    else:
        # Default based on balance
        toxicity_label = 1 if toxic_hits > civil_hits else 0

    # Beginner friendliness decision rule
    if hostile_hits > 0 or (toxicity_label == 1 and ("noob" in lower or "learn" in lower or "smurf" in lower or "new" in lower or "pemula" in lower)):
        beginner_label = -1  # Hostile
    elif welcoming_hits > 0:
        beginner_label = 1   # Welcoming
    else:
        beginner_label = 0   # Neutral / not explicitly mentioned

    # Sentiment aspect
    if voted_up and toxicity_label == 0:
        sentiment = "positive"
    elif not voted_up and toxicity_label == 1:
        sentiment = "toxic_negative"
    elif voted_up and toxicity_label == 1:
        sentiment = "toxic_positive"  # "Great game but community is cancer"
    else:
        sentiment = "constructive_negative"

    # Collect list of all detected keywords
    detected = [kw for kw in TOXIC_KEYWORDS if kw in lower] + [kw for kw in NEWBIE_HOSTILE_KEYWORDS if kw in lower] + [kw for kw in NEWBIE_WELCOMING_KEYWORDS if kw in lower]

    return toxicity_label, beginner_label, sentiment, list(set(detected))


def categorize_playtime(hours: float) -> str:
    if hours < 50:
        return "Novice (<50h)"
    elif hours < 500:
        return "Intermediate (50-500h)"
    elif hours < 2000:
        return "Advanced (500-2000h)"
    else:
        return "Veteran (2000h+)"


def process_raw_reviews(raw_json_path: str, output_parquet_path: str) -> pd.DataFrame:
    """Loads raw json reviews, applies cleaning, annotation, and exports parquet & csv."""
    logger.info("Loading raw reviews from %s", raw_json_path)
    with open(raw_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        raise ValueError(f"No reviews found in {raw_json_path}")

    records: List[Dict[str, Any]] = []
    for item in data:
        raw_text = item.get("review_text", "")
        clean_text = clean_review_text(raw_text)

        # Skip reviews with less than 3 meaningful words
        if len(clean_text.split()) < 3:
            continue

        voted_up = bool(item.get("voted_up", False))
        playtime_hours = float(item.get("playtime_forever_hours", 0.0))

        tox_label, beg_label, sentiment, detected_kws = assign_lexicon_labels(clean_text, voted_up, playtime_hours)

        record = {
            "recommendation_id": item.get("recommendation_id"),
            "language": item.get("language"),
            "raw_text": raw_text,
            "clean_text": clean_text,
            "voted_up": voted_up,
            "votes_up": item.get("votes_up", 0),
            "votes_funny": item.get("votes_funny", 0),
            "playtime_forever_hours": playtime_hours,
            "playtime_tier": categorize_playtime(playtime_hours),
            "timestamp_created": item.get("timestamp_created", 0),
            "author_steamid": item.get("author_steamid", ""),
            "author_name": item.get("author_name", ""),
            "review_url": item.get("review_url", ""),
            "toxicity_label": tox_label,
            "beginner_label": beg_label,
            "sentiment_aspect": sentiment,
            "detected_keywords": detected_kws,
        }
        records.append(record)

    df = pd.DataFrame(records)
    logger.info("Processed %d valid clean reviews.", len(df))
    logger.info("Toxicity distribution:\n%s", df["toxicity_label"].value_counts())
    logger.info("Beginner hostility distribution:\n%s", df["beginner_label"].value_counts())
    logger.info("Sentiment aspect distribution:\n%s", df["sentiment_aspect"].value_counts())

    # Save to parquet and csv
    df.to_parquet(output_parquet_path, index=False)
    csv_path = output_parquet_path.replace(".parquet", ".csv")
    df.to_csv(csv_path, index=False)
    logger.info("Saved processed dataset to %s and %s", output_parquet_path, csv_path)

    return df


if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_path = os.path.join(base_dir, "data", "raw", "dota2_reviews_raw.json")
    out_path = os.path.join(base_dir, "data", "processed", "dota2_processed.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    process_raw_reviews(raw_path, out_path)
