"""
Streamlit app for IMDB review sentiment analysis.

- Loads trained model and TF-IDF vectorizer
- Applies the same preprocessing pipeline
- Predicts sentiment for user-provided review text
"""
from __future__ import annotations

from pathlib import Path

import joblib
import streamlit as st

from src.preprocess import preprocess_text

ROOT = Path(__file__).parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "sentiment_model.joblib"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"

st.set_page_config(page_title="IMDB Review Sentiment", page_icon="⭐", layout="centered")
st.title("IMDB Review Sentiment Analyzer")

st.markdown(
	"Enter a product review below to predict whether it's positive or negative."
)

@st.cache_resource
def load_artifacts():
	model = joblib.load(MODEL_PATH)
	vectorizer = joblib.load(VECTORIZER_PATH)
	return model, vectorizer


with st.spinner("Loading model..."):
	try:
		model, vectorizer = load_artifacts()
		st.success("Model loaded.")
	except Exception:
		st.error(
			"Artifacts not found. Run the training script first to create them (python train.py)."
		)
		st.stop()


review_text = st.text_area("Your review", height=160, placeholder="Type or paste an Amazon product review here...")

if st.button("Predict sentiment", type="primary"):
	if not review_text.strip():
		st.warning("Please enter a review.")
	else:
		clean = preprocess_text(review_text)
		X = vectorizer.transform([clean])
		pred = model.predict(X)[0]
		proba = getattr(model, "predict_proba", None)
		if proba is not None:
			probs = model.predict_proba(X)[0]
			confidence = float(max(probs))
		else:
			confidence = 0.5

		label_emoji = "😊" if pred == "positive" else "😞"
		st.subheader(f"Prediction: {pred.capitalize()} {label_emoji}")
		st.caption(f"Confidence: {confidence:.2%}")

		with st.expander("Preprocessed tokens"):
			st.write(clean)

st.markdown("---")
st.caption("Tip: To train on your own data, replace data/IMDB_Dataset.csv and rerun train.py")
