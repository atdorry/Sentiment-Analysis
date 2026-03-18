# 💬 Twitter Sentiment Analysis — NLP Pipeline

A complete NLP pipeline for 3-class Twitter sentiment classification (Positive / Neutral / Negative), comparing four machine learning models from classical to deep learning.

---

## ✨ Features

- ✅ Full text preprocessing pipeline (clean → tokenise → stop-words → stem → lemmatise)
- ✅ TF-IDF vectorisation with **bigrams** for richer feature representation
- ✅ 4 models compared: Logistic Regression, Random Forest, XGBoost, Neural Network
- ✅ Exploratory data analysis with sentiment, time-of-day, and age-group charts
- ✅ Training curves (accuracy + loss) for the neural network
- ✅ Model comparison bar chart with ranked accuracy
- ✅ Clean `classification_report` + `ConfusionMatrixDisplay` for every model

---

## 📊 Dataset

| Split | Rows |
|-------|------|
| Train | 27,481 |
| Test  | 4,815 |

**Features used:** `text`, `sentiment`, `Time of Tweet`, `Country`, `Age of User`

**Class distribution (train):**
- Neutral  : 40.5%
- Positive : 31.2%
- Negative : 28.3%

---

## 🧠 Models

| Model | Notes |
|-------|-------|
| Logistic Regression | Strong baseline; C=1.0, max_iter=1000 |
| Random Forest | 200 trees, parallel training |
| XGBoost | 200 estimators, LabelEncoder for integer targets |
| Neural Network | 512→256→128→64→3, BatchNorm + Dropout, EarlyStopping |

---

## 🔧 Preprocessing Pipeline

```
Raw tweet
  → lowercase
  → remove HTML tags
  → remove URLs
  → remove @mentions and #hashtags
  → remove punctuation & numbers
  → tokenise (NLTK word_tokenize)
  → remove stop-words
  → PorterStemmer
  → WordNetLemmatizer
  → rejoin as clean string
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/atdorry/sentiment-analysis.git
cd sentiment-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Place the data files

```
sentiment-analysis/
  train.csv
  test.csv
  Sentiment_Analysis.ipynb
```

### 4. Run the notebook

```bash
jupyter notebook Sentiment_Analysis.ipynb
```

---

## 📦 Requirements

```
numpy
pandas
matplotlib
seaborn
nltk
scikit-learn
xgboost
tensorflow
keras
```

---

## 📄 License

MIT License

---

## 👤 Author

**Abdelrahman Tamer Dorry**
AI Engineering Student — Galala University
[LinkedIn](https://www.linkedin.com/in/abdelrahman-dorry) · [GitHub](https://github.com/atdorry)
