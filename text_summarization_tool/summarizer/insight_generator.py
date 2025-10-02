# summarizer/insight_generator.py
"""
Generate insights from text including:
- Key phrases and keywords
- Topics
- Sentiment analysis
- Important entities
"""

from textblob import TextBlob
from keybert import KeyBERT
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
from collections import Counter
from config import Config


class InsightGenerator:
    """
    Extracts valuable insights from text beyond basic summarization
    """
    
    def __init__(self, preprocessor):
        """
        Initialize the insight generator
        
        Args:
            preprocessor: TextPreprocessor instance
        """
        self.preprocessor = preprocessor
        self.keyword_model = KeyBERT()
    
    def extract_keywords(self, text, num_keywords=10):
        """
        Extract important keywords and phrases from text
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to extract
            
        Returns:
            list: List of (keyword, score) tuples
        """
        keywords = self.keyword_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 3),
            stop_words='english',
            top_n=num_keywords,
            use_maxsum=True,
            nr_candidates=20,
            diversity=0.7
        )
        
        return keywords
    
    def analyze_sentiment(self, text):
        """
        Analyze sentiment of the text
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Sentiment analysis results
        """
        blob = TextBlob(text)
        
        # Calculate polarity and subjectivity
        polarity = blob.sentiment.polarity  # -1 to 1
        subjectivity = blob.sentiment.subjectivity  # 0 to 1
        
        # Determine sentiment category
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        
        return {
            "sentiment": sentiment,
            "polarity": polarity,
            "subjectivity": subjectivity,
            "interpretation": self._interpret_sentiment(polarity, subjectivity)
        }
    
    def _interpret_sentiment(self, polarity, subjectivity):
        """
        Provide human-readable interpretation of sentiment
        
        Args:
            polarity (float): Polarity score
            subjectivity (float): Subjectivity score
            
        Returns:
            str: Interpretation
        """
        interpretation = []
        
        if polarity > 0.5:
            interpretation.append("very positive")
        elif polarity > 0.1:
            interpretation.append("somewhat positive")
        elif polarity < -0.5:
            interpretation.append("very negative")
        elif polarity < -0.1:
            interpretation.append("somewhat negative")
        else:
            interpretation.append("neutral")
        
        if subjectivity > 0.6:
            interpretation.append("highly subjective/opinion-based")
        elif subjectivity < 0.4:
            interpretation.append("mostly objective/factual")
        else:
            interpretation.append("balanced objectivity")
        
        return "The text is " + " and ".join(interpretation) + "."
    
    def extract_topics(self, text, num_topics=5, num_words=5):
        """
        Extract main topics from text using LDA
        
        Args:
            text (str): Input text
            num_topics (int): Number of topics to extract
            num_words (int): Number of words per topic
            
        Returns:
            list: List of topics with their top words
        """
        # Extract sentences
        sentences = self.preprocessor.extract_sentences(text)
        
        if len(sentences) < num_topics:
            num_topics = max(1, len(sentences))
        
        # Create document-term matrix
        vectorizer = CountVectorizer(
            max_features=1000,
            stop_words='english',
            max_df=0.8,
            min_df=2
        )
        
        try:
            doc_term_matrix = vectorizer.fit_transform(sentences)
            
            # Apply LDA
            lda_model = LatentDirichletAllocation(
                n_components=num_topics,
                random_state=42,
                max_iter=20
            )
            lda_model.fit(doc_term_matrix)
            
            # Extract topics
            feature_names = vectorizer.get_feature_names_out()
            topics = []
            
            for topic_idx, topic in enumerate(lda_model.components_):
                top_words_idx = topic.argsort()[-num_words:][::-1]
                top_words = [feature_names[i] for i in top_words_idx]
                topics.append({
                    "topic_id": topic_idx + 1,
                    "words": top_words,
                    "description": " + ".join(top_words)
                })
            
            return topics
            
        except Exception as e:
            return [{"topic_id": 1, "words": ["insufficient", "data"], 
                    "description": f"Error: {str(e)}"}]
    
    def get_text_statistics(self, text):
        """
        Calculate various statistics about the text
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Text statistics
        """
        sentences = self.preprocessor.extract_sentences(text)
        words = self.preprocessor.tokenize_words(text, remove_stopwords=False)
        
        return {
            "num_characters": len(text),
            "num_words": len(words),
            "num_sentences": len(sentences),
            "avg_word_length": np.mean([len(word) for word in words]) if words else 0,
            "avg_sentence_length": np.mean([len(sent.split()) for sent in sentences]) if sentences else 0,
            "unique_words": len(set(words)),
            "lexical_diversity": len(set(words)) / len(words) if words else 0
        }
    
    def generate_comprehensive_insights(self, text):
        """
        Generate all insights in one call
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Comprehensive insights
        """
        return {
            "keywords": self.extract_keywords(text, Config.NUM_KEYWORDS),
            "sentiment": self.analyze_sentiment(text),
            "topics": self.extract_topics(text, Config.NUM_TOPICS),
            "entities": self.preprocessor.extract_entities(text),
            "statistics": self.get_text_statistics(text)
        }