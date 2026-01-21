"""Test model accuracy on original dataset samples"""
import pandas as pd
import joblib
import sys
sys.path.insert(0, '.')
from src.data_preprocessing import TextPreprocessor

model = joblib.load('models/best_model.pkl')
ext = joblib.load('models/feature_extractor.pkl')
pp = TextPreprocessor()

# Test TRUE.csv samples
df = pd.read_csv('data/raw/True.csv', nrows=20)
count_real = 0
for i, row in df.iterrows():
    text = str(row['title']) + ' ' + str(row['text'])[:200]
    cleaned = pp.preprocess_text(text)
    feat = ext.transform([cleaned])
    pred = model.predict(feat)[0]
    if pred == 1:
        count_real += 1
print(f"{count_real} of 20 TRUE.csv samples classified as REAL")

# Test FAKE.csv samples  
df2 = pd.read_csv('data/raw/Fake.csv', nrows=20)
count_fake = 0
for i, row in df2.iterrows():
    text = str(row['title']) + ' ' + str(row['text'])[:200]
    cleaned = pp.preprocess_text(text)
    feat = ext.transform([cleaned])
    pred = model.predict(feat)[0]
    if pred == 0:
        count_fake += 1
print(f"{count_fake} of 20 FAKE.csv samples classified as FAKE")
