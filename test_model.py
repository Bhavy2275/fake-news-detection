"""Test the model with actual dataset samples"""
import pandas as pd
import joblib
import sys
sys.path.insert(0, '.')
from src.data_preprocessing import TextPreprocessor

model = joblib.load('models/best_model.pkl')
extractor = joblib.load('models/feature_extractor.pkl')
pp = TextPreprocessor()

# Test Specific Examples from app.py
print("\n" + "=" * 60)
print("TESTING SPECIFIC EXAMPLES FROM APP.PY")
print("=" * 60)

fake_ex = "BREAKING: Secret Memo Proves Government Hiding Truth About Corruption! A newly leaked memo from deep within the government reveals a massive cover-up involving top officials. The secret documents prove that millions of dollars have been diverted to private accounts. They don't want you to know the truth! Click here to see the shocking evidence!"
real_ex_no_reuters = "As U.S. budget fight looms, Republicans plan their strategy. The head of a conservative Republican faction in the U.S. Congress, who polled members on what they would fear from a government shutdown, called himself a “fiscal hawk”."
real_ex_reuters = "WASHINGTON (Reuters) - As U.S. budget fight looms, Republicans plan their strategy. The head of a conservative Republican faction in the U.S. Congress, who polled members on what they would fear from a government shutdown, called himself a “fiscal hawk”."

test_cases = [
    ("FAKE EX", fake_ex, 0),
    ("REAL EX (NO REUTERS)", real_ex_no_reuters, 1),
    ("REAL EX (WITH REUTERS)", real_ex_reuters, 1)
]

for name, text, expected_label in test_cases:
    cleaned = pp.preprocess_text(text)
    feat = extractor.transform([cleaned])
    prob = model.predict_proba(feat)[0]
    pred = model.predict(feat)[0]
    label = "REAL" if pred == 1 else "FAKE"
    status = "OK" if pred == expected_label else "ERR"
    target_prob = prob[1] if expected_label == 1 else prob[0]
    print(f"[{status}] {name}: Predicted {label} ({target_prob*100:.1f}% confidence)")

# Get actual samples
real_df = pd.read_csv('data/raw/True.csv', nrows=5)
fake_df = pd.read_csv('data/raw/Fake.csv', nrows=5)

print("=" * 60)
print("TESTING WITH ACTUAL TRUE.csv SAMPLES (should be REAL/1)")
print("=" * 60)
for i, row in real_df.iterrows():
    text = (row['title'] or '') + ' ' + (row['text'][:150] if row['text'] else '')
    cleaned = pp.preprocess_text(text)
    feat = extractor.transform([cleaned])
    prob = model.predict_proba(feat)[0]
    pred = model.predict(feat)[0]
    label = "REAL" if pred == 1 else "FAKE"
    correct = "OK" if pred == 1 else "WRONG"
    print(f"[{correct}] Sample {i}: {label} (REAL prob: {prob[1]*100:.1f}%)")

print("\n" + "=" * 60)
print("TESTING WITH ACTUAL FAKE.csv SAMPLES (should be FAKE/0)")
print("=" * 60)
for i, row in fake_df.iterrows():
    text = (row['title'] or '') + ' ' + (row['text'][:150] if row['text'] else '')
    cleaned = pp.preprocess_text(text)
    feat = extractor.transform([cleaned])
    prob = model.predict_proba(feat)[0]
    pred = model.predict(feat)[0]
    label = "REAL" if pred == 1 else "FAKE"
    correct = "OK" if pred == 0 else "WRONG"
    print(f"[{correct}] Sample {i}: {label} (FAKE prob: {prob[0]*100:.1f}%)")
