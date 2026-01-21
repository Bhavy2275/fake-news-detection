"""
Deep Learning Models for Fake News Detection

This module implements deep learning models:
- LSTM (Long Short-Term Memory)
- Simple Neural Network

Note: BERT implementation would require significant computational resources
and is optional based on available hardware.
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports with error handling
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        Dense, LSTM, Embedding, Dropout, 
        Bidirectional, GlobalMaxPooling1D, Input,
        Conv1D, MaxPooling1D, Flatten
    )
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. Deep learning models will be disabled.")


class LSTMModel:
    """
    LSTM-based model for fake news classification.
    """
    
    def __init__(self, max_words: int = 10000, max_len: int = 200,
                 embedding_dim: int = 128):
        """
        Initialize LSTM model.
        
        Args:
            max_words: Maximum vocabulary size
            max_len: Maximum sequence length
            embedding_dim: Dimension of word embeddings
        """
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for deep learning models.")
        
        self.max_words = max_words
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
        self.model = None
        self.history = None
    
    def build_model(self, lstm_units: int = 64, dropout_rate: float = 0.3):
        """
        Build the LSTM model architecture.
        
        Args:
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
            
        Returns:
            Compiled Keras model
        """
        self.model = Sequential([
            Embedding(self.max_words, self.embedding_dim, input_length=self.max_len),
            Bidirectional(LSTM(lstm_units, return_sequences=True)),
            GlobalMaxPooling1D(),
            Dense(64, activation='relu'),
            Dropout(dropout_rate),
            Dense(32, activation='relu'),
            Dropout(dropout_rate),
            Dense(1, activation='sigmoid')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def build_simple_model(self, dropout_rate: float = 0.3):
        """
        Build a simpler model for faster training.
        
        Args:
            dropout_rate: Dropout rate
            
        Returns:
            Compiled Keras model
        """
        self.model = Sequential([
            Embedding(self.max_words, self.embedding_dim, input_length=self.max_len),
            Conv1D(64, 5, activation='relu'),
            MaxPooling1D(pool_size=4),
            LSTM(64),
            Dense(32, activation='relu'),
            Dropout(dropout_rate),
            Dense(1, activation='sigmoid')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def prepare_data(self, texts, fit_tokenizer: bool = True):
        """
        Prepare text data for the model.
        
        Args:
            texts: List of text strings
            fit_tokenizer: Whether to fit the tokenizer
            
        Returns:
            Padded sequences
        """
        if fit_tokenizer:
            self.tokenizer.fit_on_texts(texts)
        
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=self.max_len, padding='post', truncating='post')
        
        return padded
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs: int = 10, batch_size: int = 32, patience: int = 3):
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences
            y_train: Training labels
            X_val: Validation sequences
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Input sequences
            
        Returns:
            Binary predictions (0 or 1)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        probabilities = self.model.predict(X, verbose=0)
        return (probabilities > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Input sequences
            
        Returns:
            Prediction probabilities
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        prob_positive = self.model.predict(X, verbose=0).flatten()
        prob_negative = 1 - prob_positive
        return np.column_stack([prob_negative, prob_positive])
    
    def evaluate(self, X, y):
        """
        Evaluate the model.
        
        Args:
            X: Test sequences
            y: True labels
            
        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        loss, accuracy = self.model.evaluate(X, y, verbose=0)
        y_pred = self.predict(X)
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        metrics = {
            'loss': loss,
            'accuracy': accuracy,
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1_score': f1_score(y, y_pred)
        }
        
        return metrics
    
    def save_model(self, model_path: str, tokenizer_path: str = None):
        """
        Save the model and tokenizer.
        
        Args:
            model_path: Path to save the model
            tokenizer_path: Path to save the tokenizer
        """
        if self.model is None:
            raise ValueError("No model to save.")
        
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
        
        if tokenizer_path:
            import pickle
            with open(tokenizer_path, 'wb') as f:
                pickle.dump(self.tokenizer, f)
            print(f"Tokenizer saved to {tokenizer_path}")
    
    def load_model(self, model_path: str, tokenizer_path: str = None):
        """
        Load a saved model and tokenizer.
        
        Args:
            model_path: Path to the model
            tokenizer_path: Path to the tokenizer
        """
        self.model = tf.keras.models.load_model(model_path)
        print(f"Model loaded from {model_path}")
        
        if tokenizer_path:
            import pickle
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            print(f"Tokenizer loaded from {tokenizer_path}")
    
    def summary(self):
        """Print model summary."""
        if self.model:
            self.model.summary()
        else:
            print("Model not built yet.")


class SimpleNeuralNetwork:
    """
    Simple feedforward neural network for classification.
    Works with pre-extracted features (e.g., TF-IDF).
    """
    
    def __init__(self):
        """Initialize the neural network."""
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for deep learning models.")
        
        self.model = None
        self.history = None
    
    def build_model(self, input_dim: int, hidden_units: list = [256, 128, 64],
                    dropout_rate: float = 0.3):
        """
        Build the neural network.
        
        Args:
            input_dim: Input dimension (number of features)
            hidden_units: List of hidden layer sizes
            dropout_rate: Dropout rate
            
        Returns:
            Compiled model
        """
        inputs = Input(shape=(input_dim,))
        x = inputs
        
        for units in hidden_units:
            x = Dense(units, activation='relu')(x)
            x = Dropout(dropout_rate)(x)
        
        outputs = Dense(1, activation='sigmoid')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs: int = 20, batch_size: int = 32, patience: int = 5):
        """
        Train the neural network.
        
        Args:
            X_train: Training features (can be sparse matrix)
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of epochs
            batch_size: Batch size
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        # Convert sparse matrix to dense if needed
        if hasattr(X_train, 'toarray'):
            X_train = X_train.toarray()
        if X_val is not None and hasattr(X_val, 'toarray'):
            X_val = X_val.toarray()
        
        if self.model is None:
            self.build_model(X_train.shape[1])
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """Make predictions."""
        if hasattr(X, 'toarray'):
            X = X.toarray()
        probabilities = self.model.predict(X, verbose=0)
        return (probabilities > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if hasattr(X, 'toarray'):
            X = X.toarray()
        prob_positive = self.model.predict(X, verbose=0).flatten()
        prob_negative = 1 - prob_positive
        return np.column_stack([prob_negative, prob_positive])


if __name__ == "__main__":
    if not TF_AVAILABLE:
        print("TensorFlow not available. Skipping deep learning tests.")
    else:
        print("Testing Deep Learning Models...")
        
        # Create sample data
        sample_texts = [
            "breaking news scientists discover amazing breakthrough",
            "fake story about celebrities spreading online",
            "government announces new policy changes",
            "shocking revelation turns out to be hoax",
            "local community celebrates annual festival"
        ] * 100  # Repeat for more data
        
        sample_labels = [1, 0, 1, 0, 1] * 100
        
        # Test LSTM Model
        print("\n1. Testing LSTM Model...")
        lstm = LSTMModel(max_words=1000, max_len=50)
        
        # Prepare data
        X = lstm.prepare_data(sample_texts)
        y = np.array(sample_labels)
        
        # Split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Build and train
        lstm.build_simple_model()
        lstm.summary()
        lstm.train(X_train, y_train, X_test, y_test, epochs=3, batch_size=16)
        
        # Evaluate
        metrics = lstm.evaluate(X_test, y_test)
        print(f"\nLSTM Metrics: {metrics}")
