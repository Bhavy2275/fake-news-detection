# Fake News Detection - Test Scenarios

## Project Information
- **Project Name**: Fake News Detection System
- **Version**: 1.0
- **Date**: January 2026

---

## Test Scenarios

### TS01: Fake News Classification

| Field | Details |
|-------|---------|
| **Req Id** | REQ01 |
| **Test Scenario Id** | TS01 |
| **Application/Screen** | Model Frontend (News Classification) |
| **High Level Test Conditions** | Test the model's ability to correctly classify fake news articles with sensationalist content |
| **Expected Results** | Model classifies fake news with confidence > 0.85 |
| **Priority** | High |

---

### TS02: Real News Classification

| Field | Details |
|-------|---------|
| **Req Id** | REQ02 |
| **Test Scenario Id** | TS02 |
| **Application/Screen** | Model Frontend (News Classification) |
| **High Level Test Conditions** | Test the model's ability to correctly classify legitimate news articles from credible sources |
| **Expected Results** | Model classifies real news with confidence > 0.80 |
| **Priority** | High |

---

### TS03: Text Preprocessing Pipeline

| Field | Details |
|-------|---------|
| **Req Id** | REQ03 |
| **Test Scenario Id** | TS03 |
| **Application/Screen** | Data Preprocessing Module |
| **High Level Test Conditions** | Verify text preprocessing handles various input formats (URLs, emojis, special chars) |
| **Expected Results** | Clean, normalized text suitable for model input |
| **Priority** | High |

---

### TS04: Feature Extraction

| Field | Details |
|-------|---------|
| **Req Id** | REQ04 |
| **Test Scenario Id** | TS04 |
| **Application/Screen** | Feature Extraction Module |
| **High Level Test Conditions** | Test TF-IDF, sentiment, and text statistics feature extraction |
| **Expected Results** | Features extracted with correct dimensions |
| **Priority** | Medium |

---

### TS05: Model Training Pipeline

| Field | Details |
|-------|---------|
| **Req Id** | REQ05 |
| **Test Scenario Id** | TS05 |
| **Application/Screen** | Training Pipeline |
| **High Level Test Conditions** | Test complete training pipeline from data loading to model saving |
| **Expected Results** | Model trained and saved successfully |
| **Priority** | High |

---

### TS06: Cross-Validation

| Field | Details |
|-------|---------|
| **Req Id** | REQ06 |
| **Test Scenario Id** | TS06 |
| **Application/Screen** | Model Training |
| **High Level Test Conditions** | Perform K-fold cross-validation (K=5) on multiple models |
| **Expected Results** | Consistent scores across folds, low variance |
| **Priority** | Medium |

---

### TS07: Model Performance Metrics

| Field | Details |
|-------|---------|
| **Req Id** | REQ07 |
| **Test Scenario Id** | TS07 |
| **Application/Screen** | Model Evaluation |
| **High Level Test Conditions** | Evaluate model using accuracy, precision, recall, F1, ROC-AUC |
| **Expected Results** | All metrics above 0.85 threshold |
| **Priority** | High |

---

### TS08: Streamlit Frontend Functionality

| Field | Details |
|-------|---------|
| **Req Id** | REQ08 |
| **Test Scenario Id** | TS08 |
| **Application/Screen** | Streamlit Web Application |
| **High Level Test Conditions** | Test frontend text input, analysis button, result display |
| **Expected Results** | Smooth user experience, real-time results |
| **Priority** | High |

---

### TS09: Error Handling

| Field | Details |
|-------|---------|
| **Req Id** | REQ09 |
| **Test Scenario Id** | TS09 |
| **Application/Screen** | All Modules |
| **High Level Test Conditions** | Test edge cases: empty input, very long text, special characters |
| **Expected Results** | Graceful error handling, informative messages |
| **Priority** | Medium |

---

### TS10: Model Loading and Prediction

| Field | Details |
|-------|---------|
| **Req Id** | REQ10 |
| **Test Scenario Id** | TS10 |
| **Application/Screen** | Model Frontend |
| **High Level Test Conditions** | Test loading saved model and making predictions |
| **Expected Results** | Model loads successfully, predictions returned within 2 seconds |
| **Priority** | High |

---

### TS11: Different News Topics

| Field | Details |
|-------|---------|
| **Req Id** | REQ11 |
| **Test Scenario Id** | TS11 |
| **Application/Screen** | Model Frontend |
| **High Level Test Conditions** | Test classification across different topics (politics, health, technology) |
| **Expected Results** | Consistent accuracy across topics |
| **Priority** | Medium |

---

### TS12: Confidence Score Calibration

| Field | Details |
|-------|---------|
| **Req Id** | REQ12 |
| **Test Scenario Id** | TS12 |
| **Application/Screen** | Model Frontend |
| **High Level Test Conditions** | Verify confidence scores accurately reflect prediction certainty |
| **Expected Results** | High confidence for clear cases, lower for ambiguous |
| **Priority** | Low |

---

## Scenario Summary

| Priority | Count |
|----------|-------|
| High | 7 |
| Medium | 4 |
| Low | 1 |
| **Total** | **12** |

---

## Traceability Matrix

| Req Id | Scenario Id | Test Case Ids |
|--------|-------------|---------------|
| REQ01 | TS01 | TC01 |
| REQ02 | TS02 | TC02 |
| REQ03 | TS03 | TC03, TC09 |
| REQ04 | TS04 | TC04 |
| REQ05 | TS05 | - |
| REQ06 | TS06 | TC06 |
| REQ07 | TS07 | TC05, TC06 |
| REQ08 | TS08 | TC07, TC08 |
| REQ09 | TS09 | TC08, TC09, TC10 |
| REQ10 | TS10 | TC01, TC02 |
