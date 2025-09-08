"""
Train a sentiment classifier on a small Amazon reviews dataset.

- Loads dataset with Pandas
- Cleans and preprocesses text (lowercase, punctuation removal, tokenization, stopwords, lemmatization)
- Vectorizes using TF-IDF
- Trains Logistic Regression classifier
- Evaluates: accuracy, confusion matrix, classification report
- Visualizes: word clouds (pos/neg), sentiment distribution bar chart, confusion matrix heatmap
- Saves artifacts: trained model and vectorizer
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
	accuracy_score,
	classification_report,
	confusion_matrix,
)
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud

from src.preprocess import preprocess_text


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "IMDB_Dataset.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
OUTPUTS_DIR = ROOT / "outputs"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset() -> pd.DataFrame:
	df = pd.read_csv(DATA_PATH)
	# Normalize label column
	if "text_label" in df.columns:
		df.rename(columns={"text_label": "label"}, inplace=True)
	# Coerce expected columns
	assert {"review", "label"}.issubset(df.columns), "Dataset must have 'review' and 'label' columns"
	return df


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	df["clean_review"] = df["review"].astype(str).map(preprocess_text)
	return df


def make_vectorizer() -> TfidfVectorizer:
	return TfidfVectorizer(
		ngram_range=(1, 2),
		min_df=1,
		max_df=0.95,
		sublinear_tf=True,
		norm="l2",
	)


def train_model(X_train, y_train) -> LogisticRegression:
	model = LogisticRegression(max_iter=1000)
	model.fit(X_train, y_train)
	return model


def evaluate_model(model, X_test, y_test) -> Tuple[float, np.ndarray]:
	y_pred = model.predict(X_test)
	acc = accuracy_score(y_test, y_pred)
	cm = confusion_matrix(y_test, y_pred, labels=["negative", "positive"])  # fixed label order
	print("Accuracy:", acc)
	print("\nClassification Report:\n", classification_report(y_test, y_pred))
	return acc, cm


def plot_sentiment_distribution(df: pd.DataFrame, out_path: Path) -> None:
	plt.figure(figsize=(5, 4))
	ax = sns.countplot(x="label", data=df, order=["negative", "positive"], palette="viridis")
	plt.title("Sentiment Distribution")
	plt.xlabel("Sentiment")
	plt.ylabel("Count")
	for p in ax.patches:
		ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
				ha='center', va='bottom')
	plt.tight_layout()
	plt.savefig(out_path, dpi=150)
	plt.close()


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
	plt.figure(figsize=(4, 4))
	sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
				xticklabels=["negative", "positive"],
				yticklabels=["negative", "positive"])
	plt.title("Confusion Matrix")
	plt.xlabel("Predicted")
	plt.ylabel("True")
	plt.tight_layout()
	plt.savefig(out_path, dpi=150)
	plt.close()


def generate_wordclouds(df: pd.DataFrame, out_dir: Path) -> None:
	pos_text = " ".join(df.loc[df.label == "positive", "clean_review"].astype(str))
	neg_text = " ".join(df.loc[df.label == "negative", "clean_review"].astype(str))

	wc_pos = WordCloud(width=800, height=400, background_color="white").generate(pos_text)
	wc_neg = WordCloud(width=800, height=400, background_color="white").generate(neg_text)

	plt.figure(figsize=(10, 5))
	plt.imshow(wc_pos, interpolation="bilinear")
	plt.axis("off")
	plt.title("Positive Reviews Word Cloud")
	plt.tight_layout()
	plt.savefig(out_dir / "wordcloud_positive.png", dpi=150)
	plt.close()

	plt.figure(figsize=(10, 5))
	plt.imshow(wc_neg, interpolation="bilinear")
	plt.axis("off")
	plt.title("Negative Reviews Word Cloud")
	plt.tight_layout()
	plt.savefig(out_dir / "wordcloud_negative.png", dpi=150)
	plt.close()


def main() -> None:
	print("Loading dataset...")
	df = load_dataset()

	print("Preprocessing text...")
	df = preprocess_dataframe(df)

	print("Generating visualizations...")
	plot_sentiment_distribution(df, OUTPUTS_DIR / "sentiment_distribution.png")
	generate_wordclouds(df, OUTPUTS_DIR)

	print("Vectorizing with TF-IDF...")
	vectorizer = make_vectorizer()
	X = vectorizer.fit_transform(df["clean_review"])  # type: ignore[arg-type]
	y = df["label"].values

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.3, stratify=y, random_state=42
	)

	print("Training Logistic Regression model...")
	model = train_model(X_train, y_train)

	print("Evaluating model...")
	acc, cm = evaluate_model(model, X_test, y_test)

	print(f"Accuracy: {acc:.3f}")
	plot_confusion_matrix(cm, OUTPUTS_DIR / "confusion_matrix.png")

	print("Saving artifacts...")
	joblib.dump(model, ARTIFACTS_DIR / "sentiment_model.joblib")
	joblib.dump(vectorizer, ARTIFACTS_DIR / "tfidf_vectorizer.joblib")

	print("Done. Artifacts saved in 'artifacts/' and visuals in 'outputs/'.")


if __name__ == "__main__":
	main()
