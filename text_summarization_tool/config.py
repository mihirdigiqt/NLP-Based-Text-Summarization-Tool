# config.py
"""
Configuration file for the Text Summarization Tool
Contains all hyperparameters and model configurations
"""

class Config:
    """Central configuration class for the summarization system"""
    
    # Model configurations
    ABSTRACTIVE_MODEL = "facebook/bart-large-cnn"  # Pre-trained model for abstractive summarization
    SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"  # For semantic similarity
    
    # Summarization parameters
    EXTRACTIVE_RATIO = 0.3  # Extract 30% of original text
    MIN_SUMMARY_LENGTH = 50  # Minimum summary length in tokens
    MAX_SUMMARY_LENGTH = 200  # Maximum summary length in tokens
    
    # Text processing
    MIN_SENTENCE_LENGTH = 10  # Minimum characters in a valid sentence
    MAX_SENTENCE_LENGTH = 500  # Maximum characters in a sentence
    
    # Insight generation
    NUM_KEYWORDS = 10  # Number of keywords to extract
    NUM_TOPICS = 5  # Number of topics for topic modeling
    
    # Device configuration
    DEVICE = "cuda"  # Use "cuda" for GPU, "cpu" for CPU
    
    # Language
    LANGUAGE = "english"
    
    # Cache directory
    CACHE_DIR = "./models_cache"