# summarizer/hybrid_summarizer.py
"""
Hybrid summarization combining extractive and abstractive approaches
Uses intelligent selection to produce the best possible summary
"""

from summarizer.extractive_summarizer import ExtractiveSummarizer
from summarizer.abstractive_summarizer import AbstractiveSummarizer
from summarizer.insight_generator import InsightGenerator
from config import Config


class HybridSummarizer:
    """
    Smart summarization system that combines multiple approaches
    Selects the best method based on text characteristics
    """
    
    def __init__(self, preprocessor):
        """
        Initialize all summarization components
        
        Args:
            preprocessor: TextPreprocessor instance
        """
        self.preprocessor = preprocessor
        self.extractive = ExtractiveSummarizer(preprocessor)
        self.abstractive = AbstractiveSummarizer()
        self.insight_generator = InsightGenerator(preprocessor)
    
    def summarize(self, text, method="auto", ratio=0.3, **kwargs):
        """
        Generate summary using specified or automatic method selection
        
        Args:
            text (str): Input text
            method (str): Summarization method - "extractive", "abstractive", "auto"
            ratio (float): Summary ratio for extractive methods
            **kwargs: Additional arguments
            
        Returns:
            dict: Summary and metadata
        """
        # Clean text
        clean_text = self.preprocessor.clean_text(text)
        
        # Get text statistics for decision making
        stats = self.insight_generator.get_text_statistics(clean_text)
        
        # Automatic method selection
        if method == "auto":
            method = self._select_best_method(stats)
        
        # Generate summary based on selected method
        if method == "extractive":
            summary = self._extractive_summary(clean_text, ratio)
            method_used = "extractive"
        elif method == "abstractive":
            summary = self._abstractive_summary(clean_text, **kwargs)
            method_used = "abstractive"
        elif method == "hybrid":
            summary = self._hybrid_summary(clean_text, ratio, **kwargs)
            method_used = "hybrid"
        else:
            summary = self._hybrid_summary(clean_text, ratio, **kwargs)
            method_used = "hybrid (default)"
        
        return {
            "summary": summary,
            "method_used": method_used,
            "original_length": stats["num_words"],
            "summary_length": len(summary.split()),
            "compression_ratio": len(summary.split()) / stats["num_words"] if stats["num_words"] > 0 else 0
        }
    
    def _select_best_method(self, stats):
        """
        Intelligently select the best summarization method
        
        Args:
            stats (dict): Text statistics
            
        Returns:
            str: Selected method
        """
        num_words = stats["num_words"]
        num_sentences = stats["num_sentences"]
        
        # Decision logic
        if num_words < 100:
            # Too short for summarization
            return "extractive"
        elif num_words < 300:
            # Short text - extractive works well
            return "extractive"
        elif num_words > 1000:
            # Long text - use hybrid approach
            return "hybrid"
        else:
            # Medium text - abstractive works well
            return "abstractive"
    
    def _extractive_summary(self, text, ratio):
        """Generate extractive summary"""
        return self.extractive.hybrid_extractive_summarize(text, ratio)
    
    def _abstractive_summary(self, text, **kwargs):
        """Generate abstractive summary"""
        return self.abstractive.summarize(text, **kwargs)
    
    def _hybrid_summary(self, text, ratio, **kwargs):
        """
        Generate hybrid summary by combining extractive and abstractive
        
        Args:
            text (str): Input text
            ratio (float): Ratio for extractive pre-processing
            **kwargs: Additional arguments for abstractive summarization
            
        Returns:
            str: Hybrid summary
        """
        # First, use extractive to reduce text to manageable size
        if len(text.split()) > 500:
            extracted = self.extractive.hybrid_extractive_summarize(text, ratio=0.5)
        else:
            extracted = text
        
        # Then, use abstractive to create final summary
        final_summary = self.abstractive.summarize(extracted, **kwargs)
        
        return final_summary
    
    def comprehensive_analysis(self, text, summary_method="auto", **kwargs):
        """
        Perform complete analysis including summary and insights
        
        Args:
            text (str): Input text
            summary_method (str): Method for summarization
            **kwargs: Additional arguments
            
        Returns:
            dict: Comprehensive analysis results
        """
        # Generate summary
        summary_result = self.summarize(text, method=summary_method, **kwargs)
        
        # Generate insights
        insights = self.insight_generator.generate_comprehensive_insights(text)
        
        # Combine results
        return {
            "summary": summary_result,
            "insights": insights,
            "recommendations": self._generate_recommendations(
                summary_result, 
                insights
            )
        }
    
    def _generate_recommendations(self, summary_result, insights):
        """
        Generate recommendations based on analysis
        
        Args:
            summary_result (dict): Summary results
            insights (dict): Insight analysis
            
        Returns:
            list: List of recommendations
        """
        recommendations = []
        
        # Check compression ratio
        if summary_result["compression_ratio"] > 0.7:
            recommendations.append(
                "Summary is quite long relative to original. "
                "Consider using a smaller ratio for more concise results."
            )
        
        # Check sentiment
        sentiment = insights["sentiment"]
        if abs(sentiment["polarity"]) > 0.5:
            recommendations.append(
                f"Text has strong {sentiment['sentiment'].lower()} sentiment. "
                "Consider this bias when using the summary."
            )
        
        # Check lexical diversity
        stats = insights["statistics"]
        if stats["lexical_diversity"] < 0.3:
            recommendations.append(
                "Text has low lexical diversity (repetitive vocabulary). "
                "Summary may need manual review for clarity."
            )
        
        return recommendations if recommendations else ["Summary looks good!"]