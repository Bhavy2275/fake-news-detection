# Fake News Detection System

A Machine Learning-based system that identifies and flags fake news on social media platforms by analyzing text content using Natural Language Processing (NLP) techniques.

**Repository:** [https://github.com/Bhavy2275/fake-news-detection.git](https://github.com/Bhavy2275/fake-news-detection.git)

## Project Overview

This system uses NLP techniques to classify news articles and social media posts as **real** or **fake** based on linguistic patterns, sentiment analysis, and content features. It includes a specific **Bias Mitigation** layer to ensure the model doesn't rely on publisher tags (like "Reuters") for classification.

## Features

- **Text Classification**: Classifies news/posts as Real or Fake with confidence scores.
- **Bias Mitigation**: Sanitized preprocessing to remove source-specific markers.
- **Multiple Models**: Logistic Regression (Best), Random Forest, SVM, LSTM.
- **Interactive Frontend**: Streamlit-based web interface.
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC.

## Project Structure

```
fake news/
├── app.py                      # Streamlit frontend
├── requirements.txt            # Dependencies
├── README.md                   # Project documentation
├── Project_Report.md           # Official Project Report (TCS iON Template)
├── data/
│   ├── raw/                    # Raw dataset (True.csv, Fake.csv)
│   └── processed/              # Cleaned dataset
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Text cleaning & bias mitigation
│   ├── feature_extraction.py   # TF-IDF, embeddings, sentiment
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Evaluation metrics
│   └── models/
│       ├── __init__.py
│       ├── traditional_models.py
│       └── deep_learning_models.py
├── models/                     # Saved trained models
└── docs/                       # documentation & reports
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Bhavy2275/fake-news-detection.git
cd fake-news-detection
```

2. Create virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model
```bash
python src/train.py --fake-path data/raw/Fake.csv --real-path data/raw/True.csv
```

### Running the Web Application
```bash
python -m streamlit run app.py
```

### Evaluating the Model
```bash
python src/evaluate.py
```

## Author

Developed as part of TCS iON Industry Project.
