"""
Fake News Detection - Streamlit Web Application

This is the interactive frontend for the Fake News Detection system.
Users can input news articles or social media posts and get real-time
classification results.
"""

import streamlit as st
import os
import sys
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import TextPreprocessor
from src.feature_extraction import FeatureExtractor

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .real-news {
        background-color: #C8E6C9;
        border: 2px solid #4CAF50;
    }
    .fake-news {
        background-color: #FFCDD2;
        border: 2px solid #F44336;
    }
    .confidence-high {
        color: #2E7D32;
        font-weight: bold;
    }
    .confidence-low {
        color: #C62828;
        font-weight: bold;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-size: 1.1rem;
        padding: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and feature extractor."""
    model_path = 'models/best_model.pkl'
    extractor_path = 'models/feature_extractor.pkl'
    
    if os.path.exists(model_path) and os.path.exists(extractor_path):
        model = joblib.load(model_path)
        extractor = joblib.load(extractor_path)
        return model, extractor, True
    else:
        return None, None, False


@st.cache_resource
def get_preprocessor():
    """Get the text preprocessor."""
    return TextPreprocessor()


def predict_news(text: str, model, extractor, preprocessor) -> dict:
    """
    Predict whether news is fake or real.
    
    Args:
        text: Input text
        model: Trained model
        extractor: Feature extractor
        preprocessor: Text preprocessor
        
    Returns:
        Dictionary with prediction results
    """
    # Preprocess text
    cleaned_text = preprocessor.preprocess_text(text)
    
    # Extract features
    features = extractor.transform([cleaned_text])
    
    # Get prediction and probability
    prediction = model.predict(features)[0]
    
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(features)[0]
        confidence = max(probabilities)
        prob_fake = probabilities[0]
        prob_real = probabilities[1]
    else:
        confidence = 1.0
        prob_fake = 1.0 if prediction == 0 else 0.0
        prob_real = 1.0 if prediction == 1 else 0.0
    
    result = {
        'prediction': 'REAL' if prediction == 1 else 'FAKE',
        'is_real': prediction == 1,
        'confidence': confidence,
        'probability_fake': prob_fake,
        'probability_real': prob_real,
        'cleaned_text': cleaned_text
    }
    
    return result


def display_result(result: dict):
    """Display the prediction result."""
    if result['is_real']:
        st.markdown(f"""
        <div class="result-box real-news">
            <h2>✅ REAL NEWS</h2>
            <p style="font-size: 1.5rem;">This appears to be <strong>legitimate news</strong></p>
            <p>Confidence: <span class="confidence-high">{result['confidence']*100:.1f}%</span></p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box fake-news">
            <h2>⚠️ FAKE NEWS</h2>
            <p style="font-size: 1.5rem;">This appears to be <strong>misinformation</strong></p>
            <p>Confidence: <span class="confidence-low">{result['confidence']*100:.1f}%</span></p>
        </div>
        """, unsafe_allow_html=True)


def display_probability_chart(result: dict):
    """Display probability distribution chart."""
    import plotly.graph_objects as go
    
    fig = go.Figure(data=[
        go.Bar(
            x=['Fake News', 'Real News'],
            y=[result['probability_fake'] * 100, result['probability_real'] * 100],
            marker_color=['#F44336', '#4CAF50']
        )
    ])
    
    fig.update_layout(
        title='Classification Probability',
        yaxis_title='Probability (%)',
        yaxis=dict(range=[0, 100]),
        showlegend=False,
        height=300
    )
    
    st.plotly_chart(fig, use_container_width=True)


def main():
    """Main application function."""
    # Header
    st.markdown('<div class="main-header">📰 Fake News Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Analyze news articles and social media posts to detect misinformation</div>', unsafe_allow_html=True)
    
    # Load model
    model, extractor, model_loaded = load_model()
    preprocessor = get_preprocessor()
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        This application uses **Machine Learning** and **Natural Language Processing** 
        to identify potential fake news and misinformation.
        
        **How it works:**
        1. Enter a news article or social media post
        2. Click "Analyze"
        3. Get instant classification results
        
        **Features analyzed:**
        - Text patterns and linguistic features
        - Sentiment indicators
        - Writing style characteristics
        
        **Bias Mitigation:**
        This model has been trained on sanitized data, removing publisher-specific 
        signatures (like "Reuters") to ensure classification is based on 
        **actual content** rather than source markers.
        """)
        
        st.divider()
        
        st.header("📊 Model Information")
        if model_loaded:
            st.success("✅ Model loaded successfully")
            if os.path.exists('models/model_info.json'):
                import json
                with open('models/model_info.json', 'r') as f:
                    info = json.load(f)
                st.write(f"**Model:** {info.get('model_name', 'Unknown')}")
                st.write(f"**F1 Score:** {info.get('best_f1_score', 0):.4f}")
        else:
            st.warning("⚠️ No trained model found. Using demo mode.")
            st.info("Run `python src/train.py` to train a model.")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Enter News Content")
        
        # Initialize session state for examples
        if 'example_text' not in st.session_state:
            st.session_state.example_text = ""
        
        # Text input - use example_text as default if set
        default_text = st.session_state.example_text
        news_text = st.text_area(
            "Paste the news article or social media post here:",
            value=default_text,
            height=200,
            placeholder="Enter the news content you want to analyze..."
        )
        
        # Example buttons - set example text and trigger rerun
        st.markdown("**Try these examples:**")
        example_col1, example_col2 = st.columns(2)
        
        fake_example = "BREAKING: Secret Memo Proves Government Hiding Truth About Corruption! A newly leaked memo from deep within the government reveals a massive cover-up involving top officials. The secret documents prove that millions of dollars have been diverted to private accounts. They don't want you to know the truth! Click here to see the shocking evidence!"
        real_example = "As U.S. budget fight looms, Republicans plan their strategy. The head of a conservative Republican faction in the U.S. Congress, who polled members on what they would fear from a government shutdown, called himself a “fiscal hawk”."
        
        with example_col1:
            if st.button("🔴 Fake News Example"):
                st.session_state.example_text = fake_example
                st.rerun()
        
        with example_col2:
            if st.button("🟢 Real News Example"):
                st.session_state.example_text = real_example
                st.rerun()
        
        # Clear example after use
        if st.session_state.example_text:
            st.session_state.example_text = ""
        
        # Analyze button
        analyze_clicked = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📈 Analysis Results")
        
        if analyze_clicked and news_text:
            if len(news_text.strip()) < 10:
                st.warning("Please enter more text for accurate analysis.")
            elif model_loaded:
                with st.spinner("Analyzing..."):
                    result = predict_news(news_text, model, extractor, preprocessor)
                
                # Display result
                display_result(result)
                
                # Display probability chart
                try:
                    display_probability_chart(result)
                except:
                    # Fallback if plotly not available
                    st.write(f"Fake probability: {result['probability_fake']*100:.1f}%")
                    st.write(f"Real probability: {result['probability_real']*100:.1f}%")
                
                # Additional info
                with st.expander("🔍 View Analysis Details"):
                    st.write("**Cleaned Text:**")
                    st.text(result['cleaned_text'][:500] + "..." if len(result['cleaned_text']) > 500 else result['cleaned_text'])
                    st.write(f"**Raw Prediction:** {result['prediction']}")
                    st.write(f"**Confidence Score:** {result['confidence']:.4f}")
            else:
                # Demo mode - simple rule-based detection
                st.info("Running in demo mode (no trained model)")
                
                # Simple heuristic for demo
                fake_indicators = ['breaking', 'shocking', 'urgent', 'exposed', 'secret', 
                                  'they dont want you to know', 'click here', '!!!']
                text_lower = news_text.lower()
                fake_count = sum(1 for indicator in fake_indicators if indicator in text_lower)
                
                fake_prob = min(0.9, fake_count * 0.15 + 0.2)
                is_fake = fake_prob > 0.5
                
                demo_result = {
                    'prediction': 'FAKE' if is_fake else 'REAL',
                    'is_real': not is_fake,
                    'confidence': fake_prob if is_fake else 1 - fake_prob,
                    'probability_fake': fake_prob,
                    'probability_real': 1 - fake_prob,
                    'cleaned_text': news_text
                }
                
                display_result(demo_result)
        
        elif analyze_clicked:
            st.warning("Please enter some text to analyze.")
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>🔬 Developed as part of TCS iON Industry Project</p>
        <p>Fake News Detection using Machine Learning and NLP</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
