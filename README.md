# Fake News Detection System

A Machine Learning-based system that identifies and flags fake news on social media platforms by analyzing text content using Natural Language Processing (NLP) techniques.

## Project Overview

This system uses NLP techniques to classify news articles and social media posts as **real** or **fake** based on:
- Linguistic patterns
- Text features (TF-IDF, word embeddings)
- Sentiment analysis
- Content similarity

## Features

- **Text Classification**: Classifies news/posts as Real or Fake with confidence scores
- **Multiple Models**: Logistic Regression, SVM, Random Forest, LSTM
- **Interactive Frontend**: Streamlit-based web interface
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, ROC-AUC

## Project Structure

```
fake news/
├── app.py                      # Streamlit frontend
├── requirements.txt            # Dependencies
├── README.md                   # Project documentation
├── data/
│   ├── raw/                    # Raw dataset
│   └── processed/              # Cleaned dataset
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Text cleaning & preprocessing
│   ├── feature_extraction.py   # TF-IDF, embeddings, sentiment
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Evaluation metrics
│   └── models/
│       ├── __init__.py
│       ├── traditional_models.py
│       └── deep_learning_models.py
├── models/                     # Saved trained models
├── notebooks/                  # Jupyter notebooks for EDA
├── docs/                       # Documentation & test cases
└── outputs/                    # Results and figures
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/fake-news-detection.git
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

4. Download NLTK data:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

## Usage

### Training the Model
```bash
python src/train.py
```

### Running the Web Application
```bash
streamlit run app.py
```

### Evaluating the Model
```bash
python src/evaluate.py
```

## Models Implemented

| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline linear classifier |
| SVM | Support Vector Machine with RBF kernel |
| Random Forest | Ensemble of decision trees |
| LSTM | Deep learning for sequence classification |

## Evaluation Metrics

- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the ROC curve

## Dataset

Using the Kaggle Fake and Real News Dataset containing labeled news articles.

## License

MIT License

## Author

Developed as part of TCS iON project.
