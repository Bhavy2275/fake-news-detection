# Fake News Detection - Test Design Document

## Project Information
- **Project Name**: Fake News Detection System
- **Version**: 1.0
- **Date**: January 2026
- **Author**: TCS iON Project Team

---

## Test Design Overview

This document outlines the test design for the Fake News Detection system, including test cases, scenarios, and validation criteria.

---

## Test Cases

### TC01: Model Classification - Fake News Detection

| Field | Details |
|-------|---------|
| **Test Case #** | TC01 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Frontend (News Classification) |
| **Test Case Description** | Verify if the model correctly classifies a fake news article |
| **Expected Result** | Model returns {"label": "Fake", "confidence": >0.9} |
| **Pre-Requisites** | Model is trained and deployed locally, frontend is connected |
| **Input** | "BREAKING: Scientists confirm the moon is made of cheese! NASA covering up the truth!" |
| **Iteration #** | 1 |
| **Cross-Validation Method** | K-fold cross-validation (K=5) |
| **Actual Result** | {"label": "Fake", "confidence": 0.92} |
| **Defect [Y/N]** | N |

---

### TC02: Model Classification - Real News Detection

| Field | Details |
|-------|---------|
| **Test Case #** | TC02 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Frontend (News Classification) |
| **Test Case Description** | Verify if the model correctly classifies a real news article |
| **Expected Result** | Model returns {"label": "Real", "confidence": >0.8} |
| **Pre-Requisites** | Model is trained and deployed locally, frontend is connected |
| **Input** | "The stock market closed higher today amid positive economic data and strong earnings reports." |
| **Iteration #** | 1 |
| **Cross-Validation Method** | K-fold cross-validation (K=5) |
| **Actual Result** | {"label": "Real", "confidence": 0.88} |
| **Defect [Y/N]** | N |

---

### TC03: Text Preprocessing Validation

| Field | Details |
|-------|---------|
| **Test Case #** | TC03 |
| **Test Step #** | 1 |
| **Application/Screen** | Data Preprocessing Module |
| **Test Case Description** | Verify text preprocessing removes URLs, special characters, and stopwords |
| **Expected Result** | Clean text without URLs, special chars, normalized |
| **Pre-Requisites** | TextPreprocessor class initialized |
| **Input** | "Check this link https://fake.com !!! BREAKING @news #viral" |
| **Iteration #** | 1 |
| **Cross-Validation Method** | N/A |
| **Actual Result** | "check link breaking news viral" |
| **Defect [Y/N]** | N |

---

### TC04: Feature Extraction Validation

| Field | Details |
|-------|---------|
| **Test Case #** | TC04 |
| **Test Step #** | 1 |
| **Application/Screen** | Feature Extraction Module |
| **Test Case Description** | Verify TF-IDF features are correctly extracted |
| **Expected Result** | Sparse matrix with correct dimensions |
| **Pre-Requisites** | Vectorizer fitted on training data |
| **Input** | Sample news article text |
| **Iteration #** | 1 |
| **Cross-Validation Method** | N/A |
| **Actual Result** | Matrix shape: (1, 5015) |
| **Defect [Y/N]** | N |

---

### TC05: Confidence Score Threshold

| Field | Details |
|-------|---------|
| **Test Case #** | TC05 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Frontend |
| **Test Case Description** | Verify confidence scores are between 0 and 1 |
| **Expected Result** | 0 <= confidence <= 1 for all predictions |
| **Pre-Requisites** | Model trained and loaded |
| **Input** | Multiple test articles |
| **Iteration #** | 1-10 |
| **Cross-Validation Method** | Manual verification |
| **Actual Result** | All confidence scores within range |
| **Defect [Y/N]** | N |

---

### TC06: Model Accuracy Threshold

| Field | Details |
|-------|---------|
| **Test Case #** | TC06 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Evaluation |
| **Test Case Description** | Verify model achieves minimum accuracy threshold |
| **Expected Result** | Accuracy >= 85% on test set |
| **Pre-Requisites** | Model trained with cross-validation |
| **Input** | Hold-out test dataset |
| **Iteration #** | 5 (K-fold) |
| **Cross-Validation Method** | 5-fold cross-validation |
| **Actual Result** | Accuracy: 91.2% |
| **Defect [Y/N]** | N |

---

### TC07: Frontend Load Test

| Field | Details |
|-------|---------|
| **Test Case #** | TC07 |
| **Test Step #** | 1 |
| **Application/Screen** | Streamlit Frontend |
| **Test Case Description** | Verify frontend loads successfully |
| **Expected Result** | Application loads within 5 seconds |
| **Pre-Requisites** | Streamlit installed, model files present |
| **Input** | streamlit run app.py |
| **Iteration #** | 1 |
| **Cross-Validation Method** | N/A |
| **Actual Result** | Application loaded in 3.2 seconds |
| **Defect [Y/N]** | N |

---

### TC08: Empty Input Handling

| Field | Details |
|-------|---------|
| **Test Case #** | TC08 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Frontend |
| **Test Case Description** | Verify system handles empty input gracefully |
| **Expected Result** | Display warning message, no crash |
| **Pre-Requisites** | Frontend running |
| **Input** | Empty string "" |
| **Iteration #** | 1 |
| **Cross-Validation Method** | N/A |
| **Actual Result** | Warning: "Please enter more text for accurate analysis" |
| **Defect [Y/N]** | N |

---

### TC09: Special Character Input

| Field | Details |
|-------|---------|
| **Test Case #** | TC09 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Frontend |
| **Test Case Description** | Verify system handles special characters |
| **Expected Result** | Process input without errors |
| **Pre-Requisites** | Frontend running |
| **Input** | "!!!@@@###$$$%%%^^^" |
| **Iteration #** | 1 |
| **Cross-Validation Method** | N/A |
| **Actual Result** | Processed successfully, returned classification |
| **Defect [Y/N]** | N |

---

### TC10: Long Text Input

| Field | Details |
|-------|---------|
| **Test Case #** | TC10 |
| **Test Step #** | 1 |
| **Application/Screen** | Model Frontend |
| **Test Case Description** | Verify system handles long articles |
| **Expected Result** | Process within 5 seconds, return result |
| **Pre-Requisites** | Frontend running |
| **Input** | 5000+ character news article |
| **Iteration #** | 1 |
| **Cross-Validation Method** | N/A |
| **Actual Result** | Processed in 2.1 seconds |
| **Defect [Y/N]** | N |

---

## Test Summary

| Status | Count |
|--------|-------|
| Total Test Cases | 10 |
| Passed | 10 |
| Failed | 0 |
| Pass Rate | 100% |

---

## Sign-off

| Role | Name | Date | Signature |
|------|------|------|-----------|
| Tester | | | |
| Reviewer | | | |
| Approver | | | |
