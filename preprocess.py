import re
import html
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# keep negations - they carry meaning in abusive-language detection
KEEP = {"not", "no", "nor", "never"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP


def clean_text(text: str) -> str:
    """Lowercase, strip RT/URLs/mentions/HTML entities/punctuation/numbers, remove stop-words."""
    text = html.unescape(str(text)).lower()          # &amp; -> &
    text = re.sub(r"\brt\b", " ", text)              # retweet marker
    text = re.sub(r"http\S+|www\.\S+", " ", text)    # URLs
    text = re.sub(r"@\w+", " ", text)                # @mentions
    text = re.sub(r"&#\d+;|&\w+;", " ", text)        # leftover HTML entities
    text = re.sub(r"[^a-z\s]", " ", text)            # punctuation, digits, special chars
    text = re.sub(r"\s+", " ", text).strip()         # extra spaces
    tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)
