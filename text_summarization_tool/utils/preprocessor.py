# utils/preprocessor.py
"""
Text preprocessing utilities for cleaning and preparing text data
"""

import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import spacy

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')


class TextPreprocessor:
    """
    Handles all text preprocessing operations including:
    - Text cleaning
    - Sentence tokenization
    - Word tokenization
    - Lemmatization
    - Stop word removal
    """
    
    def __init__(self, language='english'):
        """
        Initialize the preprocessor with language-specific tools
        
        Args:
            language (str): Language for processing (default: english)
        """
        self.language = language
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()
        
        # Load spaCy model for advanced NLP tasks
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model...")
            import os
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
    
    def clean_text(self, text):
        """
        Clean and normalize text
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Cleaned text
        """
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep sentence punctuation
        text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-\']', '', text)
        
        # Remove multiple punctuation marks
        text = re.sub(r'([.!?]){2,}', r'\1', text)
        
        return text.strip()
    
    def extract_sentences(self, text, min_length=10, max_length=500):
        """
        Extract valid sentences from text
        
        Args:
            text (str): Input text
            min_length (int): Minimum sentence length
            max_length (int): Maximum sentence length
            
        Returns:
            list: List of valid sentences
        """
        sentences = sent_tokenize(text)
        
        # Filter sentences by length
        valid_sentences = [
            sent.strip() for sent in sentences 
            if min_length <= len(sent) <= max_length
        ]
        
        return valid_sentences
    
    def tokenize_words(self, text, remove_stopwords=True, lemmatize=True):
        """
        Tokenize text into words with optional preprocessing
        
        Args:
            text (str): Input text
            remove_stopwords (bool): Whether to remove stop words
            lemmatize (bool): Whether to lemmatize words
            
        Returns:
            list: List of processed tokens
        """
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove non-alphabetic tokens
        tokens = [token for token in tokens if token.isalpha()]
        
        # Remove stopwords if requested
        if remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # Lemmatize if requested
        if lemmatize:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return tokens
    
    def extract_entities(self, text):
        """
        Extract named entities from text using spaCy
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Dictionary of entity types and their values
        """
        doc = self.nlp(text)
        
        entities = {}
        for ent in doc.ents:
            if ent.label_ not in entities:
                entities[ent.label_] = []
            entities[ent.label_].append(ent.text)
        
        return entities
    
    def get_pos_tags(self, text):
        """
        Get part-of-speech tags for text
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of (word, POS tag) tuples
        """
        tokens = word_tokenize(text)
        return nltk.pos_tag(tokens)