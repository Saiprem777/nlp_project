# 🎬 IMDB Sentiment Analysis (NLP Project)

This project is a **Natural Language Processing (NLP)** pipeline for **sentiment analysis** on the [IMDB movie reviews dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).  
The goal is to classify reviews as **positive** or **negative** using machine learning techniques.  

---

## 🚀 Features
- Preprocessing of text (lowercasing, tokenization, stopword removal, lemmatization/stemming)  
- Feature extraction using **TF-IDF**  
- Machine learning models for classification (**Logistic Regression / Naive Bayes / Random Forest**)  
- Model evaluation with accuracy, confusion matrix, and classification report  
- Visualizations:  
  - Sentiment distribution  
  - Word clouds for positive and negative reviews  
  - Confusion matrix heatmap  
- Interactive **Streamlit app** for live predictions  

---

## 📂 Project Structure
```
nlp_project/
│
├── app.py                # Streamlit app for demo
├── train.py              # Main training script
├── requirements.txt      # Dependencies
├── src/
│   ├── __init__.py
│   ├── preprocess.py     # Text preprocessing functions
│   └── utils.py          # Helper functions (optional)
├── data/
│   └── IMDB_Dataset.csv  # (Not included – download from Kaggle link below)
├── models/
│   └── sentiment_model.pkl   # Saved trained model
└── README.md
```

---

## 📥 Dataset
Download the dataset from Kaggle:  
👉 [IMDB Movie Reviews Dataset (50K reviews)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)  

After downloading, place the file as:  
```
data/IMDB_Dataset.csv
```

---

## 🛠️ Installation
Clone the repository and install dependencies:

```bash
git clone https://github.com/<your-username>/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
pip install -r requirements.txt
```

---

## ▶️ Usage

### 1. Train the model
```bash
python train.py
```
This will:  
- Preprocess the dataset  
- Train the ML model (default: Logistic Regression)  
- Save the trained model to `models/sentiment_model.pkl`  

---

### 2. Run the Streamlit app
```bash
streamlit run app.py
```

Then open the link in your browser (default: `http://localhost:8501`).  
You can now enter any movie review text and get an instant **positive/negative** prediction.  

---

## 📊 Results
- Achieved **~85–90% accuracy** on IMDB test dataset (Logistic Regression).  
- Word clouds show frequent words in positive vs negative reviews.  

Example Confusion Matrix:  
![confusion_matrix](docs/confusion_matrix.png)  

---

## 💡 Future Improvements
- Try deep learning models (LSTMs, BERT).  
- Deploy the Streamlit app on **Streamlit Cloud** or **Heroku**.  
- Add hyperparameter tuning with GridSearchCV.  

---

## 🤝 Contributing
Pull requests are welcome! For major changes, please open an issue first to discuss.  

---

## 📜 License
This project is licensed under the MIT License.  
