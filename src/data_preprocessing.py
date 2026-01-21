"""
Data Preprocessing Module for Fake News Detection

This module handles all text preprocessing tasks including:
- Text cleaning (removing URLs, special characters, HTML tags)
- Tokenization and normalization
- Stopword removal
- Lemmatization
- Handling missing values
"""

import re
import string
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
def download_nltk_data():
    """Download required NLTK resources."""
    resources = ['punkt', 'stopwords', 'wordnet', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except:
            pass

download_nltk_data()


class TextPreprocessor:
    """
    A comprehensive text preprocessing class for fake news detection.
    
    Attributes:
        lemmatizer: WordNet lemmatizer for word normalization
        stop_words: Set of English stopwords
    """
    
    def __init__(self):
        """Initialize the preprocessor with lemmatizer and stopwords."""
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            download_nltk_data()
            self.stop_words = set(stopwords.words('english'))
    
    def remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        return url_pattern.sub('', text)
    
    def remove_html_tags(self, text: str) -> str:
        """Remove HTML tags from text."""
        html_pattern = re.compile(r'<[^>]+>')
        return html_pattern.sub('', text)
    
    def remove_special_characters(self, text: str) -> str:
        """Remove special characters and numbers, keep only letters and spaces."""
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation from text."""
        return text.translate(str.maketrans('', '', string.punctuation))
    
    def to_lowercase(self, text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()
    
    def remove_stopwords(self, text: str) -> str:
        """Remove stopwords from text."""
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in self.stop_words]
        return ' '.join(filtered_words)
    
    def lemmatize_text(self, text: str) -> str:
        """Lemmatize words in text."""
        words = text.split()
        lemmatized_words = [self.lemmatizer.lemmatize(word) for word in words]
        return ' '.join(lemmatized_words)
    
    def remove_source_markers(self, text: str) -> str:
        """
        Remove publisher signatures and source markers (e.g., Reuters).
        Expected patterns: 
        - "WASHINGTON (Reuters) - "
        - "(Reuters) - "
        - "REUTERS - "
        """
        # Remove "LOCATION (Reuters) - " or "(Reuters) - "
        text = re.sub(r'^.*?\s?\(Reuters\)\s?-\s?', '', text)
        
        # Remove standalone "REUTERS -" or "Reuters:"
        text = re.sub(r'^\s?REUTERS\s?-\s?', '', text, flags=re.IGNORECASE)
        
        # Remove common "Reporting by..." footer
        text = re.sub(r'\(Reporting by.*?\)', '', text, flags=re.IGNORECASE)
        
        return text

    def preprocess_text(self, text: str) -> str:
        """
        Apply all preprocessing steps to a single text.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned and preprocessed text
        """
        if pd.isna(text) or text is None:
            return ""
        
        # Convert to string if necessary
        text = str(text)
        
        # Apply preprocessing steps
        text = self.remove_urls(text)
        text = self.remove_html_tags(text)
        text = self.remove_source_markers(text) # New step
        text = self.to_lowercase(text)
        text = self.remove_punctuation(text)
        text = self.remove_special_characters(text)
        text = self.remove_stopwords(text)
        text = self.lemmatize_text(text)
        
        return text
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str, 
                             new_column: str = 'cleaned_text') -> pd.DataFrame:
        """
        Apply preprocessing to a DataFrame column.
        
        Args:
            df: Input DataFrame
            text_column: Name of the column containing text
            new_column: Name for the new cleaned text column
            
        Returns:
            DataFrame with cleaned text column
        """
        df = df.copy()
        df[new_column] = df[text_column].apply(self.preprocess_text)
        return df


class DataLoader:
    """
    Class to load and prepare the fake news dataset.
    """
    
    def __init__(self, data_path: str = None):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to the dataset CSV file
        """
        self.data_path = data_path
        self.preprocessor = TextPreprocessor()
    
    def load_kaggle_dataset(self, fake_path: str, real_path: str) -> pd.DataFrame:
        """
        Load the Kaggle Fake and Real News dataset.
        
        Args:
            fake_path: Path to Fake.csv
            real_path: Path to True.csv
            
        Returns:
            Combined DataFrame with labels
        """
        # Load datasets
        fake_df = pd.read_csv(fake_path)
        real_df = pd.read_csv(real_path)
        
        # Add labels
        fake_df['label'] = 0  # 0 for Fake
        real_df['label'] = 1  # 1 for Real
        
        # Combine datasets
        df = pd.concat([fake_df, real_df], ignore_index=True)
        
        # Combine title and text for analysis
        df['full_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
        
        return df
    
    def load_single_dataset(self, file_path: str) -> pd.DataFrame:
        """
        Load a single CSV dataset.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Loaded DataFrame
        """
        return pd.read_csv(file_path)
    
    def prepare_data(self, df: pd.DataFrame, text_column: str = 'full_text',
                     label_column: str = 'label') -> pd.DataFrame:
        """
        Prepare the dataset for training.
        
        Args:
            df: Input DataFrame
            text_column: Column containing text data
            label_column: Column containing labels
            
        Returns:
            Preprocessed DataFrame
        """
        # Remove duplicates
        print(f"Original dataset size: {len(df)}")
        df = df.drop_duplicates(subset=[text_column])
        print(f"After removing duplicates: {len(df)}")
        
        # Remove missing values
        df = df.dropna(subset=[text_column, label_column])
        print(f"After removing missing values: {len(df)}")
        
        # Preprocess text
        print("Preprocessing text...")
        df = self.preprocessor.preprocess_dataframe(df, text_column)
        
        # Remove empty texts after preprocessing
        df = df[df['cleaned_text'].str.len() > 10]
        print(f"Final dataset size: {len(df)}")
        
        return df
    
    def split_data(self, df: pd.DataFrame, text_column: str = 'cleaned_text',
                   label_column: str = 'label', test_size: float = 0.2,
                   val_size: float = 0.1, random_state: int = 42):
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: Preprocessed DataFrame
            text_column: Column containing preprocessed text
            label_column: Column containing labels
            test_size: Proportion for test set
            val_size: Proportion for validation set
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        X = df[text_column].values
        y = df[label_column].values
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: separate validation set from training
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Validation set size: {len(X_val)}")
        print(f"Test set size: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test


def create_sample_dataset():
    """
    Create a sample dataset for testing purposes.
    
    Returns:
        DataFrame with sample fake and real news
    """
    fake_news = [
        "BREAKING: Scientists confirm the moon is made of cheese! NASA covering up the truth!",
        "SHOCKING: Celebrity secretly a lizard person! Photos leaked online!",
        "URGENT: Government admits to hiding aliens in secret underground base!",
        "EXPOSED: Popular vaccine causes people to become magnetic! Doctors baffled!",
        "BOMBSHELL: Famous politician caught shapeshifting on live TV!",
        "ALERT: 5G towers spreading mind control waves! Citizens report strange behavior!",
        "REVEALED: Earth is actually flat! Space agencies admit decades of lies!",
        "SCANDAL: Popular drink contains secret ingredient that controls thoughts!",
        "EXCLUSIVE: Time traveler from 2050 warns of impending robot apocalypse!",
        "BREAKING: Scientists discover that water has memory and feels emotions!"
    ]
    
    real_news = [
        "Stock market closes higher amid positive economic data and strong earnings reports.",
        "Scientists publish new study on climate change effects in peer-reviewed journal.",
        "Local government announces infrastructure improvement project for downtown area.",
        "Healthcare researchers make progress in developing new treatment for diabetes.",
        "Technology company releases quarterly earnings report showing steady growth.",
        "International summit concludes with agreements on trade and environmental policies.",
        "University researchers receive grant to study renewable energy solutions.",
        "Central bank announces decision to maintain current interest rates.",
        "Sports team wins championship after defeating rivals in final game.",
        "New transportation project aims to reduce commute times in metropolitan area."
    ]
    
    # Create DataFrame
    fake_df = pd.DataFrame({'text': fake_news, 'label': 0})
    real_df = pd.DataFrame({'text': real_news, 'label': 1})
    
    df = pd.concat([fake_df, real_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df


if __name__ == "__main__":
    # Test the preprocessing module
    print("Testing Data Preprocessing Module...")
    
    # Create sample data
    sample_df = create_sample_dataset()
    print(f"\nSample dataset created with {len(sample_df)} entries")
    
    # Initialize data loader
    loader = DataLoader()
    
    # Prepare data
    prepared_df = loader.prepare_data(sample_df, text_column='text')
    
    # Display sample
    print("\nSample preprocessed data:")
    print(prepared_df[['text', 'cleaned_text', 'label']].head())
    
    # Test preprocessing on single text
    preprocessor = TextPreprocessor()
    test_text = "BREAKING: Click here https://fake.com to see SHOCKING news!!! #fake @news"
    cleaned = preprocessor.preprocess_text(test_text)
    print(f"\nOriginal: {test_text}")
    print(f"Cleaned: {cleaned}")
