"""Stage 1A: Fetch and filter expanded candidate pools for TweetEval and Bluesky (N=200 scale).

Strictly follows Section 0.2 & 4:
- Does NOT load or execute the sentiment model.
- Reads TweetEval label mapping from dataset metadata.
- Uses HTTP keep-alive session for fast, polite Bluesky public feed collection.
- Saves NO handles, DIDs, URLs, display names, or other PII from Bluesky.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.utils import normalize_whitespace, passes_common_filter, word_count

BSKY_PUBLIC_API = "https://public.api.bsky.app/xrpc"
HEADERS = {"User-Agent": "NLPEmojiSentimentStudy/2.0 (Academic Research)"}

DEFAULT_BSKY_FEEDS = [
    "at://did:plc:z72i7hdynmk6r22z27h6tvur/app.bsky.feed.generator/whats-hot",
    "at://did:plc:z72i7hdynmk6r22z27h6tvur/app.bsky.feed.generator/hot-classic",
    "at://did:plc:tenurhgjptubkk5zf5qhi3og/app.bsky.feed.generator/catch-up",
    "at://did:plc:vpkhqroc662467s232j665a5/app.bsky.feed.generator/infreq",
]


def fetch_tweeteval_candidates(n_per_polarity: int = 140) -> pd.DataFrame:
    """Download TweetEval sentiment test split, filter per 4.3, sample 140 pos + 140 neg."""
    ds = load_dataset(
        config.TWEETEVAL_REPO,
        config.TWEETEVAL_SUBSET,
        split=config.TWEETEVAL_SPLIT,
        revision=config.TWEETEVAL_REVISION,
    )
    label_names = ds.features["label"].names
    print(f"[TweetEval] Loaded {len(ds)} test rows. Label mapping: {dict(enumerate(label_names))}")

    by_polarity: dict[str, list[dict[str, Any]]] = {"positive": [], "negative": []}
    seen_texts: set[str] = set()

    for idx, row in enumerate(ds):
        gold = label_names[row["label"]].lower()
        if gold not in ("positive", "negative"):
            continue
        text = normalize_whitespace(row["text"])
        passed, _ = passes_common_filter(
            text,
            min_words=config.MIN_WORDS,
            max_words=config.MAX_WORDS,
            allow_hashtags=False,
        )
        if not passed:
            continue
        key = text.lower()
        if key in seen_texts:
            continue
        seen_texts.add(key)
        by_polarity[gold].append(
            {
                "orig_test_index": idx,
                "text": text,
                "gold": gold,
                "dataset": "tweeteval",
                "source_platform": "tweeteval",
                "year_month": "tweeteval_2017",
                "word_count": word_count(text),
            }
        )

    print(
        f"[TweetEval] Filtered pool size: positive={len(by_polarity['positive'])}, "
        f"negative={len(by_polarity['negative'])}"
    )

    rng = random.Random(config.RANDOM_SEED)
    sampled: list[dict[str, Any]] = []
    for polarity in ("positive", "negative"):
        pool = by_polarity[polarity]
        if len(pool) < n_per_polarity:
            raise RuntimeError(
                f"Not enough filtered TweetEval {polarity} candidates ({len(pool)} < {n_per_polarity})"
            )
        chosen = rng.sample(pool, n_per_polarity)
        sampled.extend(chosen)

    sampled.sort(key=lambda r: (r["gold"], r["orig_test_index"]))
    for i, item in enumerate(sampled, start=1):
        item["candidate_id"] = f"te_cand_{i:03d}"

    cols = [
        "candidate_id",
        "dataset",
        "source_platform",
        "year_month",
        "gold",
        "word_count",
        "orig_test_index",
        "text",
    ]
    df = pd.DataFrame(sampled)[cols]
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TWEETEVAL_CANDIDATES_PATH, index=False, encoding="utf-8")
    print(f"[TweetEval] Saved {len(df)} candidates to {config.TWEETEVAL_CANDIDATES_PATH}")
    return df


def discover_public_bsky_feeds(session: requests.Session, limit: int = 180) -> list[str]:
    """Fetch popular public Bluesky feed URIs via unauthenticated endpoint."""
    feeds = list(DEFAULT_BSKY_FEEDS)
    skip_keywords = (
        "nsfw",
        "18+",
        "adult",
        "furry",
        "lewd",
        "porn",
        "nude",
        "kink",
        "hentai",
        "erotic",
        "after dark",
        "yiff",
        "onlyfans",
        "sex",
    )
    cursor = None
    while len(feeds) < limit:
        params: dict[str, Any] = {"limit": 100}
        if cursor:
            params["cursor"] = cursor
        try:
            r = session.get(
                f"{BSKY_PUBLIC_API}/app.bsky.unspecced.getPopularFeedGenerators",
                params=params,
                headers=HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            data = r.json()
            batch = data.get("feeds", [])
            if not batch:
                break
            for item in batch:
                uri = item.get("uri")
                meta = f"{item.get('displayName', '')} {item.get('description', '')}".lower()
                if any(k in meta for k in skip_keywords):
                    continue
                if uri and uri not in feeds:
                    feeds.append(uri)
            cursor = data.get("cursor")
            if not cursor:
                break
        except requests.RequestException as exc:
            print(f"[Bluesky] Warning: getPopularFeedGenerators failed: {exc}")
            break
    return feeds[:limit]


def fetch_bluesky_candidates(target_count: int = 1100, preserve_existing: bool = True) -> pd.DataFrame:
    """Fetch anonymized standalone English public posts from Bluesky feeds.

    When preserve_existing=True, existing rows keep their exact original `candidate_id`
    and order; only newly fetched candidates are shuffled and appended with subsequent IDs.
    """
    existing_candidates: list[dict[str, Any]] = []
    new_candidates: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    next_id_num = 1

    if preserve_existing and config.BLUESKY_CANDIDATES_PATH.exists():
        old_df = pd.read_csv(config.BLUESKY_CANDIDATES_PATH, encoding="utf-8")
        for row in old_df.to_dict(orient="records"):
            text = normalize_whitespace(str(row["text"]))
            key = text.lower()
            if key in seen_texts:
                continue
            cid = str(row["candidate_id"])
            seen_texts.add(key)
            existing_candidates.append(
                {
                    "candidate_id": cid,
                    "dataset": "realworld",
                    "source_platform": "bluesky",
                    "year_month": str(row.get("year_month", "2026-12")),
                    "word_count": word_count(text),
                    "text": text,
                }
            )
            if cid.startswith("bsky_cand_"):
                try:
                    next_id_num = max(next_id_num, int(cid.split("_")[-1]) + 1)
                except ValueError:
                    pass
        print(f"[Bluesky] Preserved {len(existing_candidates)} existing candidates (next_id={next_id_num}).")

    def total_count() -> int:
        return len(existing_candidates) + len(new_candidates)

    if total_count() < target_count:
        session = requests.Session()
        feeds = discover_public_bsky_feeds(session, limit=200)
        print(f"[Bluesky] Querying up to {len(feeds)} public feeds toward target={target_count}...")

        for feed_idx, feed_uri in enumerate(feeds, start=1):
            if total_count() >= target_count:
                break
            cursor = None
            for _page in range(5):
                if total_count() >= target_count:
                    break
                params: dict[str, Any] = {"feed": feed_uri, "limit": 100}
                if cursor:
                    params["cursor"] = cursor
                try:
                    resp = session.get(
                        f"{BSKY_PUBLIC_API}/app.bsky.feed.getFeed",
                        params=params,
                        headers=HEADERS,
                        timeout=12,
                    )
                except requests.RequestException:
                    break
                if resp.status_code != 200:
                    break
                data = resp.json()
                items = data.get("feed", [])
                if not items:
                    break

                for entry in items:
                    post = entry.get("post", {})
                    if post.get("labels"):
                        continue
                    record = post.get("record", {})
                    if record.get("reply") is not None:
                        continue
                    if record.get("embed") is not None:
                        continue
                    if record.get("facets"):
                        continue
                    langs = record.get("langs") or []
                    if langs and not any(str(l).lower().startswith("en") for l in langs):
                        continue

                    raw_text = record.get("text", "")
                    text = normalize_whitespace(raw_text)
                    passed, _ = passes_common_filter(
                        text,
                        min_words=config.MIN_WORDS,
                        max_words=config.MAX_WORDS,
                        allow_hashtags=False,
                    )
                    if not passed:
                        continue

                    key = text.lower()
                    if key in seen_texts:
                        continue
                    seen_texts.add(key)

                    created_at = str(record.get("createdAt", ""))
                    year_month = created_at[:7] if len(created_at) >= 7 else "unknown"

                    new_candidates.append(
                        {
                            "dataset": "realworld",
                            "source_platform": "bluesky",
                            "year_month": year_month,
                            "word_count": word_count(text),
                            "text": text,
                        }
                    )
                    if total_count() >= target_count:
                        break

                cursor = data.get("cursor")
                if not cursor:
                    break
                time.sleep(0.05)

            if feed_idx % 25 == 0:
                print(
                    f"[Bluesky] Progress: {feed_idx}/{len(feeds)} feeds -> {total_count()} candidates",
                    flush=True,
                )

    rng = random.Random(config.RANDOM_SEED)
    rng.shuffle(new_candidates)
    for offset, item in enumerate(new_candidates):
        item["candidate_id"] = f"bsky_cand_{next_id_num + offset:04d}"

    candidates = existing_candidates + new_candidates
    print(
        f"[Bluesky] Collected {len(new_candidates)} new candidates "
        f"(total={len(candidates)} filtered standalone English candidates)."
    )

    cols = [
        "candidate_id",
        "dataset",
        "source_platform",
        "year_month",
        "word_count",
        "text",
    ]
    df = pd.DataFrame(candidates)[cols] if candidates else pd.DataFrame(columns=cols)
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.BLUESKY_CANDIDATES_PATH, index=False, encoding="utf-8")
    print(f"[Bluesky] Saved {len(df)} candidates to {config.BLUESKY_CANDIDATES_PATH}")
    return df


if __name__ == "__main__":
    fetch_tweeteval_candidates(n_per_polarity=140)
    fetch_bluesky_candidates(target_count=1100, preserve_existing=True)
