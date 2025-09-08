"""
Text preprocessing utilities for sentiment analysis.
Includes: lowercasing, punctuation removal, tokenization, stopword removal, and lemmatization.
"""
from __future__ import annotations

import re
from typing import Iterable, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Ensure required NLTK resources are available (safe to call multiple times)
_NLTK_PACKAGES = [
	("punkt", "tokenizers/punkt"),
	("punkt_tab", "tokenizers/punkt_tab"),  # newer NLTK may require this
	("wordnet", "corpora/wordnet"),
	("omw-1.4", "corpora/omw-1.4"),
	("stopwords", "corpora/stopwords"),
]


def _ensure_nltk_data() -> None:
	for pkg, path in _NLTK_PACKAGES:
		try:
			nltk.data.find(path)
		except LookupError:
			nltk.download(pkg, quiet=True)


_ensure_nltk_data()

_LEMMATIZER = WordNetLemmatizer()
_STOPWORDS = set(stopwords.words("english"))
# Extend stopwords with common review words that carry little sentiment signal
_STOPWORDS.update({"product", "item", "amazon", "one", "use", "used"})


_non_alpha_regex = re.compile(r"[^a-zA-Z\s]")
_multi_space_regex = re.compile(r"\s+")


def clean_text(text: str) -> str:
	"""Basic cleaning: lowercase and remove punctuation/special characters."""
	if not isinstance(text, str):
		return ""
	text = text.lower()
	text = _non_alpha_regex.sub(" ", text)
	text = _multi_space_regex.sub(" ", text).strip()
	return text


def tokenize(text: str) -> List[str]:
	"""Tokenize the input text using NLTK word_tokenize with simple fallback."""
	if not text:
		return []
	try:
		from nltk.tokenize import word_tokenize

		return word_tokenize(text)
	except Exception:
		# Simple whitespace fallback
		return text.split()


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
	return [t for t in tokens if t not in _STOPWORDS]


def lemmatize(tokens: Iterable[str]) -> List[str]:
	return [_LEMMATIZER.lemmatize(t) for t in tokens]


def preprocess_text(text: str) -> str:
	"""
	Full preprocessing pipeline returning a space-joined string ready for vectorizers.
	Steps: clean -> tokenize -> remove stopwords -> lemmatize -> join
	"""
	cleaned = clean_text(text)
	tokens = tokenize(cleaned)
	tokens = remove_stopwords(tokens)
	tokens = lemmatize(tokens)
	return " ".join(tokens)
