# summarizer/extractive_summarizer.py
"""
Extractive summarization using multiple algorithms:
- TF-IDF based summarization
- TextRank algorithm
- LexRank algorithm
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from sentence_transformers import SentenceTransformer
from config import Config


class ExtractiveSummarizer:
    """
    Implements multiple extractive summarization techniques
    Extracts the most important sentences from the original text
    """
    
    def __init__(self, preprocessor):
        """
        Initialize the extractive summarizer
        
        Args:
            preprocessor: TextPreprocessor instance
        """
        self.preprocessor = preprocessor
        self.sentence_model = SentenceTransformer(Config.SENTENCE_TRANSFORMER_MODEL)
    
    def tfidf_summarize(self, text, ratio=0.3):
        """
        Summarize text using TF-IDF scoring
        
        Args:
            text (str): Input text
            ratio (float): Proportion of sentences to keep
            
        Returns:
            str: Extracted summary
        """
        # Extract sentences
        sentences = self.preprocessor.extract_sentences(text)
        
        if len(sentences) <= 2:
            return text
        
        # Calculate number of sentences to extract
        num_sentences = max(1, int(len(sentences) * ratio))
        
        # Create TF-IDF matrix
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        # Calculate sentence scores (sum of TF-IDF scores)
        sentence_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        
        # Get top sentences
        top_indices = sentence_scores.argsort()[-num_sentences:][::-1]
        top_indices = sorted(top_indices)  # Maintain original order
        
        # Create summary
        summary = ' '.join([sentences[i] for i in top_indices])
        
        return summary
    
    def textrank_summarize(self, text, ratio=0.3):
        """
        Summarize text using TextRank algorithm (similar to PageRank)
        
        Args:
            text (str): Input text
            ratio (float): Proportion of sentences to keep
            
        Returns:
            str: Extracted summary
        """
        sentences = self.preprocessor.extract_sentences(text)
        
        if len(sentences) <= 2:
            return text
        
        # Calculate number of sentences to extract
        num_sentences = max(1, int(len(sentences) * ratio))
        
        # Get sentence embeddings
        sentence_embeddings = self.sentence_model.encode(sentences)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(sentence_embeddings)
        
        # Create graph
        nx_graph = nx.from_numpy_array(similarity_matrix)
        
        # Apply PageRank algorithm
        scores = nx.pagerank(nx_graph)
        
        # Get top sentences
        ranked_sentences = sorted(
            ((scores[i], i, s) for i, s in enumerate(sentences)), 
            reverse=True
        )
        
        # Select top sentences and maintain original order
        top_indices = sorted([i for _, i, _ in ranked_sentences[:num_sentences]])
        summary = ' '.join([sentences[i] for i in top_indices])
        
        return summary
    
    def lexrank_summarize(self, text, ratio=0.3, threshold=0.1):
        """
        Summarize text using LexRank algorithm
        
        Args:
            text (str): Input text
            ratio (float): Proportion of sentences to keep
            threshold (float): Similarity threshold for creating edges
            
        Returns:
            str: Extracted summary
        """
        sentences = self.preprocessor.extract_sentences(text)
        
        if len(sentences) <= 2:
            return text
        
        num_sentences = max(1, int(len(sentences) * ratio))
        
        # Get sentence embeddings
        sentence_embeddings = self.sentence_model.encode(sentences)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(sentence_embeddings)
        
        # Apply threshold to create binary adjacency matrix
        adjacency_matrix = (similarity_matrix > threshold).astype(int)
        np.fill_diagonal(adjacency_matrix, 0)
        
        # Calculate degree (number of connections for each sentence)
        degrees = adjacency_matrix.sum(axis=1)
        
        # Avoid division by zero
        degrees = np.where(degrees == 0, 1, degrees)
        
        # Create normalized matrix
        normalized_matrix = adjacency_matrix / degrees[:, np.newaxis]
        
        # Power iteration to find stationary distribution
        num_iterations = 100
        scores = np.ones(len(sentences)) / len(sentences)
        
        damping_factor = 0.85
        for _ in range(num_iterations):
            scores = (1 - damping_factor) / len(sentences) + \
                     damping_factor * normalized_matrix.T.dot(scores)
        
        # Get top sentences
        top_indices = sorted(
            range(len(scores)), 
            key=lambda i: scores[i], 
            reverse=True
        )[:num_sentences]
        
        top_indices = sorted(top_indices)  # Maintain original order
        summary = ' '.join([sentences[i] for i in top_indices])
        
        return summary
    
    def hybrid_extractive_summarize(self, text, ratio=0.3):
        """
        Combine multiple extractive methods for better results
        
        Args:
            text (str): Input text
            ratio (float): Proportion of sentences to keep
            
        Returns:
            str: Extracted summary
        """
        sentences = self.preprocessor.extract_sentences(text)
        
        if len(sentences) <= 2:
            return text
        
        num_sentences = max(1, int(len(sentences) * ratio))
        
        # Get scores from different methods
        # TF-IDF scores
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(sentences)
        tfidf_scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        tfidf_scores = tfidf_scores / (tfidf_scores.max() + 1e-10)  # Normalize
        
        # TextRank scores
        sentence_embeddings = self.sentence_model.encode(sentences)
        similarity_matrix = cosine_similarity(sentence_embeddings)
        nx_graph = nx.from_numpy_array(similarity_matrix)
        textrank_scores = nx.pagerank(nx_graph)
        textrank_scores = np.array([textrank_scores[i] for i in range(len(sentences))])
        textrank_scores = textrank_scores / (textrank_scores.max() + 1e-10)  # Normalize
        
        # Combine scores (weighted average)
        combined_scores = 0.5 * tfidf_scores + 0.5 * textrank_scores
        
        # Get top sentences
        top_indices = combined_scores.argsort()[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        summary = ' '.join([sentences[i] for i in top_indices])
        
        return summary