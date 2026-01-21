# PROJECT REPORT: Fake News Detection System

**Industry Project Title:** Fake News Detection using Machine Learning and NLP  
**Name of the Company:** TCS iON Industry Project  
**Name of the Institute:** [Student's Institute Name]  

---

| Start Date | End Date | Total Effort (hrs.) | Project Environment | Tools used |
| :--- | :--- | :--- | :--- | :--- |
| [Start Date] | 2026-01-20 | [Total Hours] | Python 3.10+ | Scikit-learn, Streamlit, NLTK, Pandas, Plotly |

---

## TABLE OF CONTENT

1.  [Acknowledgements](#1-acknowledgements)
2.  [Objective and Scope](#2-objective-and-scope)
3.  [Problem Statement](#3-problem-statement)
4.  [Existing Approaches](#4-existing-approaches)
5.  [Approach / Methodology - Tools and Technologies used](#5-approach--methodology)
6.  [Workflow](#6-workflow)
7.  [Assumptions](#7-assumptions)
8.  [Implementation - Data collection, Processing Steps, Diagrams](#8-implementation)
9.  [Solution Design](#9-solution-design)
10. [Challenges & Opportunities](#10-challenges--opportunities)
11. [Reflections on the project](#11-reflections-on-the-project)
12. [Recommendations](#12-recommendations)
13. [Outcome / Conclusion](#13-outcome--conclusion)
14. [Enhancement Scope](#14-enhancement-scope)
15. [Link to code and executable file](#15-link-to-code)
16. [Research questions and responses](#16-research-questions)
17. [References](#17-references)

---

### 1. Acknowledgements
I would like to express my gratitude to the TCS iON Industry Project team for providing this opportunity to work on a real-world problem. Special thanks to the mentors and the open-source community for the tools and datasets that made this project possible.

### 2. Objective and Scope
The primary objective is to develop a Machine Learning-based system capable of identifying and flagging fake news on social media platforms. The scope Includes:
- Analyzing text content using NLP.
- Classifying news as Real or Fake with high confidence.
- Providing an interactive web interface for real-time detection.

### 3. Problem Statement
The proliferation of misinformation on social platforms causes panic, influences elections, and spreads false healthcare advice. A robust, automated system is needed to help users distinguish between verified news and fabricated content.

### 4. Existing Approaches
Traditional approaches rely on manual fact-checking (slow) or simple keyword blacklists (easily bypassed). Machine learning models like Naive Bayes or baseline Logistic Regression often suffer from "source bias" where they learn to identify specific publishers rather than the actual linguistic patterns of misinformation.

### 5. Approach / Methodology
We utilize a supervised learning approach using the following stack:
- **Language**: Python
- **NLP**: NLTK (Tokenization, Lemmatization, Stopword removal).
- **Features**: TF-IDF Vectorization, Text Statistics (word count, unique ratio), Sentiment Analysis.
- **Models**: Logistic Regression, Random Forest, and Ensemble methods.
- **Interface**: Streamlit for the web dashboard.

### 6. Workflow
1.  **Data Ingestion**: Loading Kaggle Fake/Real news datasets.
2.  **Sanitization**: Removing source-specific markers (e.g., "Reuters") to prevent model bias.
3.  **Preprocessing**: Cleaning HTML, URLs, and lemmatizing text.
4.  **Feature Engineering**: Generating TF-IDF vectors and sentiment scores.
5.  **Training**: Optimizing models via cross-validation.
6.  **Deployment**: Serving the model via a Streamlit web app.

### 7. Assumptions
- The training dataset is representative of common news styles.
- Professional "Real" news follows standard linguistic conventions.
- "Fake" news often uses sensationalist language and extreme sentiment.

### 8. Implementation
**Processing Steps:**
- **URL/HTML Removal**: Stripping noisy technical markers.
- **Source Masking**: Removing signatures like "WASHINGTON (Reuters) -" to ensure content-based learning.
- **Stopword Removal**: Eliminating low-signal words.
- **Lemmatization**: Reducing words to their root forms (e.g., "running" to "run").

**Metrics Table:**
| Metric | Score |
| :--- | :--- |
| Accuracy | 98.7% |
| F1-Score | 98.8% |
| Precision | 98.4% |
| Recall | 99.2% |

### 9. Solution Design
The system uses a modular architecture:
- `src/data_preprocessing.py`: Core cleaning logic.
- `src/feature_extraction.py`: Converts text to numerical vectors.
- `src/train.py`: The model pipeline.
- `app.py`: The user-facing dashboard.

### 10. Challenges & Opportunities
**Challenge**: The original model had a 99% "Reuters bias," failing to recognize real news if the "Reuters" tag was missing.
**Solution**: Implemented a "Source Marker Sanitizer" in the preprocessing pipeline. This corrected the bias, as verified in our final tests.

### 11. Reflections on the project
The most critical takeaway was that high accuracy in ML doesn't always mean a "good" model. Detecting the "Reuters" bias showed the importance of exploratory data analysis and robustness testing.

### 12. Recommendations
Integrate with social media APIs (Twitter/X) to provide browser extensions that shadow-classify posts in real-time.

### 13. Outcome / Conclusion
The system successfully identifies misinformation with 98.8% F1-score. It is now robust against publisher signatures and relies on linguistic content.

### 14. Enhancement Scope
- **BERT/Transfomer models**: For deeper semantic understanding.
- **Source Credibility API**: Adding a secondary check on the article's URL domain.

### 15. Link to code
Codebase is structured in the local directory and mirrored at: [https://github.com/Bhavy2275/fake-news-detection.git](https://github.com/Bhavy2275/fake-news-detection.git)

### 16. Research questions
**Q: How does the model handle satire?**  
**A:** Satire remains a challenge as it mimics legitimate news structure but uses extreme content. Future versions will incorporate irony detection.

### 17. References
1.  Kaggle Fake and Real News Dataset.
2.  NLTK Documentation.
3.  Scikit-Learn Model Selection Guide.
