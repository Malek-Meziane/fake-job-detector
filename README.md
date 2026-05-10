# Fake Job Posting Detector

An end-to-end NLP + ML system that detects fraudulent job postings 
using real scraped LinkedIn data combined with the EMSCAD academic 
dataset of verified fake postings.

## Demo
![Demo](fake_job_detector_demo.gif)

## Results

| Model | ROC-AUC | Accuracy |
|-------|---------|----------|
| Logistic Regression | 0.9971 | 97% |
| Random Forest | 1.0000 | 100% (excluded — overfitting) |
| XGBoost | 0.9983 | 98% |

## How it works

1. Scrapes real job postings from LinkedIn using JobSpy
2. Combines with EMSCAD verified fake job dataset
3. NLP pipeline: cleaning, tokenisation, stopword removal, stemming
4. Feature engineering: TF-IDF (5000 words + bigrams) + 10 red flag features
5. Trains 3 models — automatically selects best (excludes perfect scores)
6. Explains predictions with SHAP + human-readable red flag checklist

## Run with Docker (recommended)

The easiest way to run the project — no Python setup needed.

```bash
docker build -t fake-job-detector .
docker run -p 8501:8501 fake-job-detector
```

Then open: http://localhost:8501

## Run locally

### Requirements
- Python 3.10+
- Kaggle account (to download EMSCAD dataset)

### Installation
```bash
git clone https://github.com/Malek-Meziane/fake-job-detector.git
cd fake-job-detector
python -m venv .venv
.venv\Scripts\activate.bat   # Windows
source .venv/bin/activate    # Mac/Linux
pip install -r requirements.txt
```

### Download the dataset
Download `fake_job_postings.csv` from:
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

Place it in `data/raw/`

### Scrape real jobs
```bash
python -c "from src.scraper import scrape_linkedin_jobs; scrape_linkedin_jobs('data scientist', 'France', 50)"
```

### Train the model
```bash
python -c "
from src.data_loader import load_real_jobs, load_fake_jobs, merge_datasets
from src.preprocessor import preprocess_dataset
from src.features import build_features
from src.model import split_data, train_logistic_regression, train_random_forest, train_xgboost, select_and_save_best
real = load_real_jobs()
fake = load_fake_jobs()
df = merge_datasets(real, fake)
df = preprocess_dataset(df)
X, y, vectorizer = build_features(df)
X_train, X_test, y_train, y_test = split_data(X, y)
lr = train_logistic_regression(X_train, y_train)
rf = train_random_forest(X_train, y_train)
xgb = train_xgboost(X_train, y_train)
models = {'LR': lr, 'RF': rf, 'XGB': xgb}
select_and_save_best(models, X_test, y_test)
"
```

### Run the app
```bash
streamlit run app.py
```

## Project structure
fake_job_detector/
├── src/
│   ├── scraper.py          ← LinkedIn job scraping (JobSpy)
│   ├── data_loader.py      ← merge real + fake datasets
│   ├── preprocessor.py     ← NLP cleaning pipeline
│   ├── features.py         ← TF-IDF + 10 red flag features
│   ├── model.py            ← train, evaluate, auto-select best
│   └── explainer.py        ← SHAP + red flag report
├── app.py                  ← Streamlit interface
├── Dockerfile              ← Docker containerisation
├── .dockerignore
└── requirements.txt

## Technical choices
- **Real scraped data** — LinkedIn jobs via JobSpy, not a static dataset
- **Dual features** — TF-IDF captures word patterns, red flags capture fraud structure
- **Bigrams** — captures "no experience", "work from home" as single features
- **Overfitting guard** — automatically excludes models with perfect scores
- **Dual explainability** — SHAP for technical users, red flag checklist for everyone
- **Docker** — fully containerised, runs anywhere with one command

## What I'd add next
- URL scraping: paste a job URL instead of copying text
- More training data: scrape more job categories and locations
- BERT embeddings instead of TF-IDF for richer text understanding
- Browser extension to analyse jobs directly on LinkedIn
- CI/CD pipeline with GitHub Actions