"""Shared text filtering, validation, and model-card preprocessing helpers."""

import re
import unicodedata
import emoji

# Emoticon patterns (Section 4.3: exclude text emoticons like :) :( xD etc.)
EMOTICON_REGEX = re.compile(
    r"(?:"
    r"(?<!\w)(?:[:;=8xX][\-oO\*']?[\)\]\(\[dDpP/\:\}\{@\|\\3>])(?!\w)"
    r"|(?<!\w)(?:[\)\]\(\[dDpP/\:\}\{@\|\\][\-oO\*']?[:;=8])(?!\w)"
    r"|(?<!\w)(?:[xX][dD]+)(?!\w)"
    r"|(?<!\w)(?:<3|</3|\^_\^|\^\^|T_T|;-;|>_<|-_-|o_o|O_O|o_O|O_o|u_u|U_U|uwu|owo)(?!\w)"
    r")"
)

# URLs, mentions, hashtags, emails, phone-like strings
URL_REGEX = re.compile(
    r"(?:https?://\S+|www\.\S+|\bhttp\b|\bhttps\b|\bt\.co/\S+|\b[a-z0-9.-]+\.(?:com|org|net|io|gov|edu|co|uk|app|bsky\.social)\b)",
    re.IGNORECASE,
)
MENTION_REGEX = re.compile(r"@\w+|@(?:\s|$)")
EMAIL_REGEX = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_REGEX = re.compile(r"(?:\+?\d[\d\-\s\(\)]{7,}\d)")
HASHTAG_REGEX = re.compile(r"#\w+")
HTML_ENTITY_REGEX = re.compile(r"&(?:amp|lt|gt|quot|apos);")


def has_emoji_or_symbol(text: str) -> bool:
    """Return True if text contains any Unicode emoji, pictograph, or variation selector."""
    if emoji.emoji_count(text) > 0:
        return True
    for ch in text:
        cp = ord(ch)
        if (
            0x1F000 <= cp <= 0x1FAFF
            or 0x2600 <= cp <= 0x27BF
            or 0xFE00 <= cp <= 0xFE0F
            or cp == 0x200D
            or unicodedata.category(ch) == "So"
        ):
            return True
    return False


def has_emoticon(text: str) -> bool:
    """Return True if text contains common ASCII/text emoticons."""
    return bool(EMOTICON_REGEX.search(text))


def has_mention_or_url_or_pii(text: str) -> bool:
    """Return True if text contains @mentions, URLs/http placeholders, emails, or phone numbers."""
    if MENTION_REGEX.search(text) or "@user" in text.lower():
        return True
    if URL_REGEX.search(text):
        return True
    if EMAIL_REGEX.search(text) or PHONE_REGEX.search(text):
        return True
    return False


def has_hashtag(text: str) -> bool:
    """Return True if text contains any hashtag."""
    return bool(HASHTAG_REGEX.search(text))


def is_mostly_ascii_english(text: str) -> bool:
    """Heuristic check ensuring standard English punctuation/characters only."""
    # Allow standard ASCII plus curly quotes / em-dash / en-dash / ellipsis
    allowed_extra = {"\u2018", "\u2019", "\u201c", "\u201d", "\u2013", "\u2014", "\u2026"}
    for ch in text:
        if ord(ch) < 128 or ch in allowed_extra:
            continue
        return False
    # Must contain alphabetic English words
    alpha_chars = sum(c.isalpha() for c in text)
    return alpha_chars >= 15


def normalize_whitespace(text: str) -> str:
    """Collapse internal newlines/tabs/multiple spaces into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    """Return whitespace-delimited word count."""
    return len(text.split())


def passes_common_filter(
    text: str,
    min_words: int = 5,
    max_words: int = 25,
    allow_hashtags: bool = False,
) -> tuple[bool, str]:
    """Check Section 4.3 automated criteria. Returns (passed, reason)."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return False, "empty"
    if not is_mostly_ascii_english(cleaned):
        return False, "non_ascii_or_non_english"
    wc = word_count(cleaned)
    if wc < min_words or wc > max_words:
        return False, f"word_count_{wc}"
    if has_emoji_or_symbol(cleaned):
        return False, "contains_emoji"
    if has_emoticon(cleaned):
        return False, "contains_emoticon"
    if has_mention_or_url_or_pii(cleaned):
        return False, "contains_mention_url_or_pii"
    if not allow_hashtags and has_hashtag(cleaned):
        return False, "contains_hashtag"
    if HTML_ENTITY_REGEX.search(cleaned):
        return False, "contains_html_entity"
    if cleaned.endswith("\u2026") or cleaned.endswith("..."):
        return False, "truncated_ellipsis"
    # Exclude retweet prefixes or quote-like artifacts
    if cleaned.lower().startswith("rt "):
        return False, "retweet_prefix"
    return True, "ok"


def preprocess_model_card(text: str) -> str:
    """Exact preprocessing from cardiffnlp/twitter-roberta-base-sentiment-latest model card.

    Replaces @mention with @user and http* tokens with http.
    Does NOT remove or demojize emojis. Identical across all 3 conditions.
    """
    new_text = []
    for t in text.split(" "):
        t = "@user" if t.startswith("@") and len(t) > 1 else t
        t = "http" if t.startswith("http") else t
        new_text.append(t)
    return " ".join(new_text)
