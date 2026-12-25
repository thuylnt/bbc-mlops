"""Text cleaning: same steps as the original scripts, each one switchable from conf/."""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer


def download_nltk_data() -> None:
    for resource in ("corpora/stopwords", "corpora/wordnet", "corpora/omw-1.4"):
        name = resource.split("/")[1]
        try:
            nltk.data.find(f"{resource}.zip")
        except LookupError:
            if not nltk.download(name, quiet=True):
                raise RuntimeError(f"NLTK resource {name} could not be downloaded")


def build_cleaner(cfg):
    """Return a function str -> str configured by conf/preprocessing."""
    download_nltk_data()
    pattern = re.compile(cfg.token_pattern)
    removed = set()
    if cfg.remove_stopwords:
        removed = set(stopwords.words("english")) - set(cfg.kept_stopwords)

    normalizers = {
        "lemma": WordNetLemmatizer().lemmatize,
        "stem": SnowballStemmer("english").stem,
        "none": lambda word: word,
    }
    if cfg.normalizer not in normalizers:
        raise ValueError(f"normalizer must be one of {list(normalizers)}, got {cfg.normalizer}")
    normalize = normalizers[cfg.normalizer]

    def clean(text: str) -> str:
        if cfg.lowercase:
            text = text.lower()
        words = (w for w in pattern.findall(text) if w not in removed)
        return " ".join(normalize(w) for w in words if len(w) >= cfg.min_token_length)

    return clean
