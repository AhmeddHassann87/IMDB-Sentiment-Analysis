# CineSense — IMDB Review Sentiment Studio

## Run locally
1. Install dependencies:
   pip install -r requirements.txt
2. Place `IMDB_Dataset.csv` (columns: `review`, `sentiment`) in the same folder as `app.py`
   — or just run the app and upload it from the sidebar.
3. Launch:
   streamlit run app.py

If no CSV is found and none is uploaded, the app falls back to a small built-in
demo dataset so it never breaks — just with limited data.

## Pages
- Overview — dataset stats & sample reviews
- Exploratory Analysis — class balance, length distributions, HTML/duplicate stats
- Text Cleaning Lab — before/after cleaning, try your own text
- Word Frequency & Clouds — top words + word clouds per sentiment
- Model Training & Evaluation — trains Logistic Regression / Naive Bayes / Linear SVM live, with metrics, confusion matrices, ROC curves
- Model Interpretability — top words driving positive/negative predictions (Logistic Regression coefficients)
- Try It Yourself — live sentiment prediction with confidence gauge
