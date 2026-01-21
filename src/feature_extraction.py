"""
Feature Extraction Module for Fake News Detection

This module handles feature extraction including:
- TF-IDF vectorization
- Word embeddings (Word2Vec)
- Sentiment analysis
- Text statistics features
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import re
import warnings
warnings.filterwarnings('ignore')


class TFIDFFeatureExtractor:
    """
    TF-IDF based feature extraction.
    """
    
    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2),
                 min_df: int = 2, max_df: float = 0.95):
        """
        Initialize TF-IDF vectorizer.
        
        Args:
            max_features: Maximum number of features
            ngram_range: Range of n-grams to use
            min_df: Minimum document frequency
            max_df: Maximum document frequency
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True
        )
        self.is_fitted = False
    
    def fit(self, texts):
        """Fit the vectorizer on training texts."""
        self.vectorizer.fit(texts)
        self.is_fitted = True
        return self
    
    def transform(self, texts):
        """Transform texts to TF-IDF features."""
        if not self.is_fitted:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts):
        """Fit and transform texts."""
        self.is_fitted = True
        return self.vectorizer.fit_transform(texts)
    
    def get_feature_names(self):
        """Get feature names."""
        return self.vectorizer.get_feature_names_out()


class TextStatisticsExtractor:
    """
    Extract statistical features from text.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_features(self, text: str) -> dict:
        """
        Extract statistical features from a single text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of features
        """
        if not isinstance(text, str):
            text = str(text) if text else ""
        
        words = text.split()
        sentences = text.split('.')
        
        features = {
            'word_count': len(words),
            'char_count': len(text),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'sentence_count': len([s for s in sentences if s.strip()]),
            'avg_sentence_length': len(words) / max(len(sentences), 1),
            'unique_word_ratio': len(set(words)) / max(len(words), 1),
            'uppercase_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
            'exclamation_count': text.count('!'),
            'question_count': text.count('?'),
            'digit_count': sum(1 for c in text if c.isdigit()),
        }
        
        return features
    
    def extract_batch(self, texts) -> np.ndarray:
        """
        Extract features from multiple texts.
        
        Args:
            texts: List of texts
            
        Returns:
            NumPy array of features
        """
        features_list = []
        for text in texts:
            features = self.extract_features(text)
            features_list.append(list(features.values()))
        return np.array(features_list)
    
    def fit(self, texts):
        """Fit the scaler on training texts."""
        features = self.extract_batch(texts)
        self.scaler.fit(features)
        self.is_fitted = True
        return self
    
    def transform(self, texts):
        """Transform texts to scaled statistical features."""
        features = self.extract_batch(texts)
        if self.is_fitted:
            return self.scaler.transform(features)
        return features
    
    def fit_transform(self, texts):
        """Fit and transform texts."""
        features = self.extract_batch(texts)
        self.is_fitted = True
        return self.scaler.fit_transform(features)


class SentimentFeatureExtractor:
    """
    Extract sentiment-based features from text.
    Uses a simple lexicon-based approach.
    """
    
    def __init__(self):
        # Simple sentiment lexicons
        self.positive_words = {
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic',
            'positive', 'success', 'successful', 'happy', 'joy', 'love',
            'best', 'better', 'right', 'true', 'correct', 'real', 'genuine',
            'honest', 'reliable', 'trustworthy', 'verified', 'confirmed'
        }
        
        self.negative_words = {
            'bad', 'terrible', 'awful', 'horrible', 'worst', 'negative',
            'fail', 'failure', 'sad', 'angry', 'hate', 'wrong', 'false',
            'fake', 'lie', 'lies', 'hoax', 'scam', 'fraud', 'corrupt',
            'shocking', 'breaking', 'urgent', 'exposed', 'scandal'
        }
        
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_features(self, text: str) -> dict:
        """
        Extract sentiment features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of sentiment features
        """
        if not isinstance(text, str):
            text = str(text) if text else ""
        
        words = set(text.lower().split())
        
        positive_count = len(words.intersection(self.positive_words))
        negative_count = len(words.intersection(self.negative_words))
        total_words = max(len(words), 1)
        
        features = {
            'positive_word_count': positive_count,
            'negative_word_count': negative_count,
            'positive_ratio': positive_count / total_words,
            'negative_ratio': negative_count / total_words,
            'sentiment_score': (positive_count - negative_count) / total_words,
        }
        
        return features
    
    def extract_batch(self, texts) -> np.ndarray:
        """Extract sentiment features from multiple texts."""
        features_list = []
        for text in texts:
            features = self.extract_features(text)
            features_list.append(list(features.values()))
        return np.array(features_list)
    
    def fit(self, texts):
        """Fit the scaler."""
        features = self.extract_batch(texts)
        self.scaler.fit(features)
        self.is_fitted = True
        return self
    
    def transform(self, texts):
        """Transform texts to sentiment features."""
        features = self.extract_batch(texts)
        if self.is_fitted:
            return self.scaler.transform(features)
        return features
    
    def fit_transform(self, texts):
        """Fit and transform texts."""
        features = self.extract_batch(texts)
        self.is_fitted = True
        return self.scaler.fit_transform(features)


class FeatureExtractor:
    """
    Combined feature extractor that includes TF-IDF, text statistics,
    and sentiment features.
    """
    
    def __init__(self, tfidf_max_features: int = 5000,
                 use_text_stats: bool = True,
                 use_sentiment: bool = True):
        """
        Initialize the combined feature extractor.
        
        Args:
            tfidf_max_features: Maximum TF-IDF features
            use_text_stats: Whether to include text statistics
            use_sentiment: Whether to include sentiment features
        """
        self.tfidf_extractor = TFIDFFeatureExtractor(max_features=tfidf_max_features)
        self.text_stats_extractor = TextStatisticsExtractor()
        self.sentiment_extractor = SentimentFeatureExtractor()
        
        self.use_text_stats = use_text_stats
        self.use_sentiment = use_sentiment
        self.is_fitted = False
    
    def fit(self, texts):
        """Fit all extractors."""
        self.tfidf_extractor.fit(texts)
        
        if self.use_text_stats:
            self.text_stats_extractor.fit(texts)
        
        if self.use_sentiment:
            self.sentiment_extractor.fit(texts)
        
        self.is_fitted = True
        return self
    
    def transform(self, texts):
        """Transform texts to combined features."""
        # TF-IDF features
        tfidf_features = self.tfidf_extractor.transform(texts)
        
        features_list = [tfidf_features]
        
        # Text statistics features
        if self.use_text_stats:
            text_stats = self.text_stats_extractor.transform(texts)
            features_list.append(csr_matrix(text_stats))
        
        # Sentiment features
        if self.use_sentiment:
            sentiment = self.sentiment_extractor.transform(texts)
            features_list.append(csr_matrix(sentiment))
        
        # Combine all features
        combined_features = hstack(features_list)
        
        return combined_features
    
    def fit_transform(self, texts):
        """Fit and transform texts."""
        self.fit(texts)
        return self.transform(texts)
    
    def get_feature_info(self):
        """Get information about extracted features."""
        info = {
            'tfidf_features': len(self.tfidf_extractor.get_feature_names()),
            'text_stats_features': 10 if self.use_text_stats else 0,
            'sentiment_features': 5 if self.use_sentiment else 0
        }
        info['total_features'] = sum(info.values())
        return info


if __name__ == "__main__":
    # Test the feature extraction module
    print("Testing Feature Extraction Module...")
    
    # Sample texts
    texts = [
        "BREAKING Scientists confirm the moon is made of cheese NASA covering up",
        "Stock market closes higher amid positive economic data strong earnings",
        "SHOCKING Celebrity secretly lizard person Photos leaked online",
        "University researchers receive grant study renewable energy solutions",
        "URGENT Government admits hiding aliens secret underground base"
    ]
    
    # Test TF-IDF extractor
    print("\n1. Testing TF-IDF Extractor...")
    tfidf = TFIDFFeatureExtractor(max_features=100)
    tfidf_features = tfidf.fit_transform(texts)
    print(f"TF-IDF features shape: {tfidf_features.shape}")
    
    # Test text statistics extractor
    print("\n2. Testing Text Statistics Extractor...")
    stats = TextStatisticsExtractor()
    stats_features = stats.fit_transform(texts)
    print(f"Text stats features shape: {stats_features.shape}")
    print(f"Sample features: {stats.extract_features(texts[0])}")
    
    # Test sentiment extractor
    print("\n3. Testing Sentiment Extractor...")
    sentiment = SentimentFeatureExtractor()
    sentiment_features = sentiment.fit_transform(texts)
    print(f"Sentiment features shape: {sentiment_features.shape}")
    print(f"Sample features: {sentiment.extract_features(texts[0])}")
    
    # Test combined extractor
    print("\n4. Testing Combined Feature Extractor...")
    extractor = FeatureExtractor(tfidf_max_features=100)
    combined = extractor.fit_transform(texts)
    print(f"Combined features shape: {combined.shape}")
    print(f"Feature info: {extractor.get_feature_info()}")
