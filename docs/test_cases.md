# Fake News Detection - Test Cases

## Project Information
- **Project Name**: Fake News Detection System
- **Version**: 1.0
- **Date**: January 2026

---

## Test Cases

### TC01: Fake News Classification

| Field | Details |
|-------|---------|
| **Test Case #** | TC01 |
| **Test Case Description** | Verify model classifies obvious fake news correctly |
| **Application/Screen** | Streamlit Frontend |
| **Test Step #** | 1 |
| **Test Step Description** | Enter fake news article with sensationalist content |
| **Expected Result** | Label: "FAKE", Confidence > 0.85 |
| **Pre-Requisites** | Model trained, frontend running |
| **Test Data** | "BREAKING: Scientists confirm the moon is made of cheese! NASA has been hiding this truth for decades!" |

---

### TC02: Real News Classification

| Field | Details |
|-------|---------|
| **Test Case #** | TC02 |
| **Test Case Description** | Verify model classifies legitimate news correctly |
| **Application/Screen** | Streamlit Frontend |
| **Test Step #** | 1 |
| **Test Step Description** | Enter real news article with factual content |
| **Expected Result** | Label: "REAL", Confidence > 0.80 |
| **Pre-Requisites** | Model trained, frontend running |
| **Test Data** | "The stock market closed higher today, with the S&P 500 gaining 1.2% amid positive economic data." |

---

### TC03: URL Removal in Preprocessing

| Field | Details |
|-------|---------|
| **Test Case #** | TC03 |
| **Test Case Description** | Verify preprocessing removes URLs from text |
| **Application/Screen** | Data Preprocessing Module |
| **Test Step #** | 1 |
| **Test Step Description** | Process text containing URLs |
| **Expected Result** | URLs removed from output text |
| **Pre-Requisites** | TextPreprocessor initialized |
| **Test Data** | "Check this https://example.com for more info" |

---

### TC04: HTML Tag Removal

| Field | Details |
|-------|---------|
| **Test Case #** | TC04 |
| **Test Case Description** | Verify preprocessing removes HTML tags |
| **Application/Screen** | Data Preprocessing Module |
| **Test Step #** | 1 |
| **Test Step Description** | Process text containing HTML |
| **Expected Result** | HTML tags removed |
| **Pre-Requisites** | TextPreprocessor initialized |
| **Test Data** | "<p>This is <b>bold</b> text</p>" |

---

### TC05: Stopword Removal

| Field | Details |
|-------|---------|
| **Test Case #** | TC05 |
| **Test Case Description** | Verify preprocessing removes stopwords |
| **Application/Screen** | Data Preprocessing Module |
| **Test Step #** | 1 |
| **Test Step Description** | Process text with common stopwords |
| **Expected Result** | Stopwords (the, is, a, an) removed |
| **Pre-Requisites** | TextPreprocessor initialized, NLTK data downloaded |
| **Test Data** | "This is a test of the system" |

---

### TC06: TF-IDF Feature Extraction

| Field | Details |
|-------|---------|
| **Test Case #** | TC06 |
| **Test Case Description** | Verify TF-IDF vectorization works correctly |
| **Application/Screen** | Feature Extraction Module |
| **Test Step #** | 1 |
| **Test Step Description** | Extract TF-IDF features from text |
| **Expected Result** | Sparse matrix with max_features columns |
| **Pre-Requisites** | TFIDFFeatureExtractor initialized |
| **Test Data** | ["sample text one", "sample text two"] |

---

### TC07: Sentiment Feature Extraction

| Field | Details |
|-------|---------|
| **Test Case #** | TC07 |
| **Test Case Description** | Verify sentiment features are extracted |
| **Application/Screen** | Feature Extraction Module |
| **Test Step #** | 1 |
| **Test Step Description** | Extract sentiment features from text |
| **Expected Result** | Positive/negative word counts, sentiment score |
| **Pre-Requisites** | SentimentFeatureExtractor initialized |
| **Test Data** | "This is great news! Amazing discovery!" |

---

### TC08: Model Training Completion

| Field | Details |
|-------|---------|
| **Test Case #** | TC08 |
| **Test Case Description** | Verify training pipeline completes successfully |
| **Application/Screen** | Training Module |
| **Test Step #** | 1 |
| **Test Step Description** | Run training with sample data |
| **Expected Result** | Models trained, best model saved |
| **Pre-Requisites** | All dependencies installed |
| **Test Data** | Sample dataset (20 examples) |

---

### TC09: Model Accuracy Validation

| Field | Details |
|-------|---------|
| **Test Case #** | TC09 |
| **Test Case Description** | Verify model achieves minimum accuracy |
| **Application/Screen** | Model Evaluation |
| **Test Step #** | 1 |
| **Test Step Description** | Evaluate model on test set |
| **Expected Result** | Accuracy >= 85% |
| **Pre-Requisites** | Model trained on full dataset |
| **Test Data** | Hold-out test set |

---

### TC10: Cross-Validation Consistency

| Field | Details |
|-------|---------|
| **Test Case #** | TC10 |
| **Test Case Description** | Verify K-fold cross-validation shows consistent results |
| **Application/Screen** | Model Evaluation |
| **Test Step #** | 1 |
| **Test Step Description** | Perform 5-fold cross-validation |
| **Expected Result** | Standard deviation < 0.05 across folds |
| **Pre-Requisites** | Model initialized |
| **Test Data** | Full training dataset |

---

### TC11: Frontend Loading

| Field | Details |
|-------|---------|
| **Test Case #** | TC11 |
| **Test Case Description** | Verify Streamlit app loads correctly |
| **Application/Screen** | Streamlit Frontend |
| **Test Step #** | 1 |
| **Test Step Description** | Start Streamlit application |
| **Expected Result** | Application loads within 10 seconds |
| **Pre-Requisites** | Streamlit installed, port available |
| **Test Data** | N/A |

---

### TC12: Frontend Text Input

| Field | Details |
|-------|---------|
| **Test Case #** | TC12 |
| **Test Case Description** | Verify text area accepts user input |
| **Application/Screen** | Streamlit Frontend |
| **Test Step #** | 1 |
| **Test Step Description** | Enter text in input area |
| **Expected Result** | Text displayed in input area |
| **Pre-Requisites** | Frontend running |
| **Test Data** | "Test news article" |

---

### TC13: Analyze Button Functionality

| Field | Details |
|-------|---------|
| **Test Case #** | TC13 |
| **Test Case Description** | Verify Analyze button triggers classification |
| **Application/Screen** | Streamlit Frontend |
| **Test Step #** | 1 |
| **Test Step Description** | Click Analyze button after entering text |
| **Expected Result** | Classification result displayed |
| **Pre-Requisites** | Frontend running, text entered |
| **Test Data** | Any news article |

---

### TC14: Empty Input Handling

| Field | Details |
|-------|---------|
| **Test Case #** | TC14 |
| **Test Case Description** | Verify system handles empty input |
| **Application/Screen** | Streamlit Frontend |
| **Test Step #** | 1 |
| **Test Step Description** | Click Analyze with empty input |
| **Expected Result** | Warning message displayed |
| **Pre-Requisites** | Frontend running |
| **Test Data** | "" (empty string) |

---

### TC15: Model File Loading

| Field | Details |
|-------|---------|
| **Test Case #** | TC15 |
| **Test Case Description** | Verify saved model loads correctly |
| **Application/Screen** | Model Loading |
| **Test Step #** | 1 |
| **Test Step Description** | Load model from pkl file |
| **Expected Result** | Model loaded without errors |
| **Pre-Requisites** | Model file exists |
| **Test Data** | models/best_model.pkl |

---

## Test Summary

| Category | Count |
|----------|-------|
| Preprocessing Tests | 3 |
| Feature Extraction Tests | 2 |
| Model Training Tests | 2 |
| Model Evaluation Tests | 2 |
| Frontend Tests | 5 |
| Model Loading Tests | 1 |
| **Total** | **15** |
