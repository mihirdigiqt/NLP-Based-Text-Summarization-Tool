# utils/evaluator.py
"""
Evaluation module for assessing summary quality using multiple metrics:
- ROUGE scores (Recall-Oriented Understudy for Gisting Evaluation)
- BLEU scores (Bilingual Evaluation Understudy)
- Semantic similarity
- Readability metrics
- Coherence analysis
- Coverage metrics
"""

import numpy as np
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize, sent_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
import re
from collections import Counter
import math


class SummaryEvaluator:
    """
    Comprehensive evaluation system for text summaries
    Provides multiple metrics to assess summary quality
    """
    
    def __init__(self):
        """Initialize the evaluator with required models and scorers"""
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL', 'rougeLsum'],
            use_stemmer=True
        )
        
        # Initialize sentence transformer for semantic similarity
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # BLEU smoothing function
        self.smoothing = SmoothingFunction()
    
    def evaluate_summary(self, summary, reference_text, reference_summary=None):
        """
        Comprehensive evaluation of a summary
        
        Args:
            summary (str): Generated summary to evaluate
            reference_text (str): Original source text
            reference_summary (str, optional): Human-written reference summary
            
        Returns:
            dict: Complete evaluation metrics
        """
        evaluation = {
            'rouge_scores': self.calculate_rouge_scores(summary, reference_text),
            'semantic_similarity': self.calculate_semantic_similarity(summary, reference_text),
            'coverage': self.calculate_coverage(summary, reference_text),
            'readability': self.calculate_readability(summary),
            'coherence': self.calculate_coherence(summary),
            'compression_ratio': self.calculate_compression_ratio(summary, reference_text),
            'informativeness': self.calculate_informativeness(summary, reference_text),
            'redundancy': self.calculate_redundancy(summary),
            'diversity': self.calculate_lexical_diversity(summary)
        }
        
        # If reference summary is provided, calculate additional metrics
        if reference_summary:
            evaluation['bleu_score'] = self.calculate_bleu_score(summary, reference_summary)
            evaluation['reference_similarity'] = self.calculate_semantic_similarity(
                summary, reference_summary
            )
        
        # Calculate overall quality score
        evaluation['overall_score'] = self._calculate_overall_score(evaluation)
        evaluation['quality_rating'] = self._get_quality_rating(evaluation['overall_score'])
        
        return evaluation
    
    def calculate_rouge_scores(self, summary, reference):
        """
        Calculate ROUGE scores (standard metric for summarization)
        
        ROUGE-1: Unigram overlap
        ROUGE-2: Bigram overlap
        ROUGE-L: Longest common subsequence
        
        Args:
            summary (str): Generated summary
            reference (str): Reference text
            
        Returns:
            dict: ROUGE scores with precision, recall, and F1
        """
        scores = self.rouge_scorer.score(reference, summary)
        
        rouge_results = {}
        for metric, score in scores.items():
            rouge_results[metric] = {
                'precision': score.precision,
                'recall': score.recall,
                'f1': score.fmeasure
            }
        
        return rouge_results
    
    def calculate_bleu_score(self, summary, reference):
        """
        Calculate BLEU score (measures n-gram precision)
        
        Args:
            summary (str): Generated summary
            reference (str): Reference summary
            
        Returns:
            dict: BLEU scores for different n-grams
        """
        # Tokenize
        summary_tokens = word_tokenize(summary.lower())
        reference_tokens = word_tokenize(reference.lower())
        
        # Calculate BLEU scores for different n-grams
        bleu_scores = {
            'bleu-1': sentence_bleu(
                [reference_tokens], 
                summary_tokens, 
                weights=(1, 0, 0, 0),
                smoothing_function=self.smoothing.method1
            ),
            'bleu-2': sentence_bleu(
                [reference_tokens], 
                summary_tokens, 
                weights=(0.5, 0.5, 0, 0),
                smoothing_function=self.smoothing.method1
            ),
            'bleu-3': sentence_bleu(
                [reference_tokens], 
                summary_tokens, 
                weights=(0.33, 0.33, 0.33, 0),
                smoothing_function=self.smoothing.method1
            ),
            'bleu-4': sentence_bleu(
                [reference_tokens], 
                summary_tokens, 
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=self.smoothing.method1
            ),
        }
        
        return bleu_scores
    
    def calculate_semantic_similarity(self, summary, reference):
        """
        Calculate semantic similarity using sentence embeddings
        
        Args:
            summary (str): Generated summary
            reference (str): Reference text
            
        Returns:
            dict: Semantic similarity metrics
        """
        # Get embeddings
        summary_embedding = self.semantic_model.encode([summary])
        reference_embedding = self.semantic_model.encode([reference])
        
        # Calculate cosine similarity
        similarity = cosine_similarity(summary_embedding, reference_embedding)[0][0]
        
        # Sentence-level similarity
        summary_sentences = sent_tokenize(summary)
        reference_sentences = sent_tokenize(reference)
        
        if summary_sentences and reference_sentences:
            summary_sent_embeddings = self.semantic_model.encode(summary_sentences)
            reference_sent_embeddings = self.semantic_model.encode(reference_sentences)
            
            # Calculate maximum similarity for each summary sentence
            similarities = cosine_similarity(
                summary_sent_embeddings, 
                reference_sent_embeddings
            )
            
            avg_max_similarity = np.mean(np.max(similarities, axis=1))
        else:
            avg_max_similarity = similarity
        
        return {
            'overall_similarity': float(similarity),
            'sentence_similarity': float(avg_max_similarity),
            'interpretation': self._interpret_similarity(similarity)
        }
    
    def calculate_coverage(self, summary, reference):
        """
        Calculate how well the summary covers important content
        
        Args:
            summary (str): Generated summary
            reference (str): Original text
            
        Returns:
            dict: Coverage metrics
        """
        # Tokenize and get unique words
        summary_words = set(word_tokenize(summary.lower()))
        reference_words = set(word_tokenize(reference.lower()))
        
        # Remove stopwords for content coverage
        from nltk.corpus import stopwords
        try:
            stop_words = set(stopwords.words('english'))
        except:
            stop_words = set()
        
        summary_content = summary_words - stop_words
        reference_content = reference_words - stop_words
        
        # Calculate coverage
        if reference_content:
            content_coverage = len(summary_content & reference_content) / len(reference_content)
        else:
            content_coverage = 0
        
        # Named entity coverage
        summary_entities = self._extract_simple_entities(summary)
        reference_entities = self._extract_simple_entities(reference)
        
        if reference_entities:
            entity_coverage = len(summary_entities & reference_entities) / len(reference_entities)
        else:
            entity_coverage = 1.0
        
        return {
            'content_coverage': float(content_coverage),
            'entity_coverage': float(entity_coverage),
            'overall_coverage': float((content_coverage + entity_coverage) / 2)
        }
    
    def calculate_readability(self, text):
        """
        Calculate readability metrics
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Readability scores
        """
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        
        if not sentences or not words:
            return {
                'flesch_reading_ease': 0,
                'flesch_kincaid_grade': 0,
                'avg_sentence_length': 0,
                'interpretation': 'Text too short to analyze'
            }
        
        # Count syllables (approximation)
        syllable_count = sum(self._count_syllables(word) for word in words)
        
        # Flesch Reading Ease
        # Higher scores indicate easier readability (0-100)
        if len(sentences) > 0 and len(words) > 0:
            flesch_reading_ease = 206.835 - 1.015 * (len(words) / len(sentences)) - \
                                 84.6 * (syllable_count / len(words))
            flesch_reading_ease = max(0, min(100, flesch_reading_ease))
        else:
            flesch_reading_ease = 0
        
        # Flesch-Kincaid Grade Level
        if len(sentences) > 0 and len(words) > 0:
            flesch_kincaid_grade = 0.39 * (len(words) / len(sentences)) + \
                                  11.8 * (syllable_count / len(words)) - 15.59
            flesch_kincaid_grade = max(0, flesch_kincaid_grade)
        else:
            flesch_kincaid_grade = 0
        
        return {
            'flesch_reading_ease': float(flesch_reading_ease),
            'flesch_kincaid_grade': float(flesch_kincaid_grade),
            'avg_sentence_length': len(words) / len(sentences),
            'interpretation': self._interpret_readability(flesch_reading_ease)
        }
    
    def calculate_coherence(self, text):
        """
        Calculate text coherence using sentence similarity
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Coherence metrics
        """
        sentences = sent_tokenize(text)
        
        if len(sentences) < 2:
            return {
                'coherence_score': 1.0,
                'interpretation': 'Single sentence - fully coherent'
            }
        
        # Get sentence embeddings
        embeddings = self.semantic_model.encode(sentences)
        
        # Calculate consecutive sentence similarities
        coherence_scores = []
        for i in range(len(embeddings) - 1):
            similarity = cosine_similarity(
                embeddings[i].reshape(1, -1),
                embeddings[i + 1].reshape(1, -1)
            )[0][0]
            coherence_scores.append(similarity)
        
        avg_coherence = np.mean(coherence_scores)
        
        return {
            'coherence_score': float(avg_coherence),
            'min_coherence': float(min(coherence_scores)),
            'max_coherence': float(max(coherence_scores)),
            'interpretation': self._interpret_coherence(avg_coherence)
        }
    
    def calculate_compression_ratio(self, summary, reference):
        """
        Calculate compression ratio
        
        Args:
            summary (str): Summary text
            reference (str): Original text
            
        Returns:
            dict: Compression metrics
        """
        summary_words = len(word_tokenize(summary))
        reference_words = len(word_tokenize(reference))
        
        if reference_words == 0:
            compression = 0
        else:
            compression = summary_words / reference_words
        
        return {
            'compression_ratio': float(compression),
            'summary_words': summary_words,
            'reference_words': reference_words,
            'interpretation': self._interpret_compression(compression)
        }
    
    def calculate_informativeness(self, summary, reference):
        """
        Calculate how informative the summary is
        Based on important words and concepts retained
        
        Args:
            summary (str): Summary text
            reference (str): Original text
            
        Returns:
            dict: Informativeness metrics
        """
        # Get word frequencies from reference
        reference_words = word_tokenize(reference.lower())
        word_freq = Counter(reference_words)
        
        # Get summary words
        summary_words = word_tokenize(summary.lower())
        
        # Calculate informativeness based on word importance
        total_importance = sum(word_freq.values())
        captured_importance = sum(word_freq.get(word, 0) for word in summary_words)
        
        if total_importance > 0:
            informativeness = captured_importance / total_importance
        else:
            informativeness = 0
        
        # Calculate unique information ratio
        unique_words_ref = len(set(reference_words))
        unique_words_sum = len(set(summary_words))
        
        if unique_words_ref > 0:
            unique_info_ratio = unique_words_sum / unique_words_ref
        else:
            unique_info_ratio = 0
        
        return {
            'informativeness_score': float(informativeness),
            'unique_info_ratio': float(unique_info_ratio),
            'interpretation': self._interpret_informativeness(informativeness)
        }
    
    def calculate_redundancy(self, text):
        """
        Calculate redundancy in the summary
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Redundancy metrics
        """
        sentences = sent_tokenize(text)
        
        if len(sentences) < 2:
            return {
                'redundancy_score': 0.0,
                'interpretation': 'Single sentence - no redundancy'
            }
        
        # Get sentence embeddings
        embeddings = self.semantic_model.encode(sentences)
        
        # Calculate all pairwise similarities
        similarities = cosine_similarity(embeddings)
        
        # Get upper triangle (exclude diagonal)
        redundancy_scores = []
        for i in range(len(similarities)):
            for j in range(i + 1, len(similarities)):
                redundancy_scores.append(similarities[i][j])
        
        avg_redundancy = np.mean(redundancy_scores) if redundancy_scores else 0
        max_redundancy = max(redundancy_scores) if redundancy_scores else 0
        
        return {
            'redundancy_score': float(avg_redundancy),
            'max_redundancy': float(max_redundancy),
            'interpretation': self._interpret_redundancy(avg_redundancy)
        }
    
    def calculate_lexical_diversity(self, text):
        """
        Calculate lexical diversity (vocabulary richness)
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Diversity metrics
        """
        words = word_tokenize(text.lower())
        
        if not words:
            return {
                'type_token_ratio': 0,
                'interpretation': 'No words found'
            }
        
        unique_words = len(set(words))
        total_words = len(words)
        
        # Type-Token Ratio (TTR)
        ttr = unique_words / total_words
        
        # Root TTR (corrected for text length)
        root_ttr = unique_words / math.sqrt(total_words)
        
        return {
            'type_token_ratio': float(ttr),
            'root_ttr': float(root_ttr),
            'unique_words': unique_words,
            'total_words': total_words,
            'interpretation': self._interpret_diversity(ttr)
        }
    
    def compare_summaries(self, summaries_dict, reference_text):
        """
        Compare multiple summaries
        
        Args:
            summaries_dict (dict): Dictionary of {name: summary_text}
            reference_text (str): Original text
            
        Returns:
            dict: Comparative evaluation
        """
        results = {}
        
        for name, summary in summaries_dict.items():
            results[name] = self.evaluate_summary(summary, reference_text)
        
        # Add rankings
        rankings = self._rank_summaries(results)
        
        return {
            'individual_results': results,
            'rankings': rankings,
            'best_summary': rankings['overall'][0],
            'comparison_matrix': self._create_comparison_matrix(results)
        }
    
    def _calculate_overall_score(self, evaluation):
        """
        Calculate weighted overall quality score
        
        Args:
            evaluation (dict): Evaluation metrics
            
        Returns:
            float: Overall score (0-100)
        """
        weights = {
            'rouge': 0.25,
            'semantic': 0.20,
            'coverage': 0.20,
            'readability': 0.15,
            'coherence': 0.10,
            'informativeness': 0.10
        }
        
        score = 0
        
        # ROUGE F1 average
        rouge_avg = np.mean([
            evaluation['rouge_scores']['rouge1']['f1'],
            evaluation['rouge_scores']['rouge2']['f1'],
            evaluation['rouge_scores']['rougeL']['f1']
        ])
        score += rouge_avg * 100 * weights['rouge']
        
        # Semantic similarity
        score += evaluation['semantic_similarity']['overall_similarity'] * 100 * weights['semantic']
        
        # Coverage
        score += evaluation['coverage']['overall_coverage'] * 100 * weights['coverage']
        
        # Readability (normalize Flesch Reading Ease)
        readability_norm = evaluation['readability']['flesch_reading_ease']
        score += readability_norm * weights['readability']
        
        # Coherence
        score += evaluation['coherence']['coherence_score'] * 100 * weights['coherence']
        
        # Informativeness
        score += evaluation['informativeness']['informativeness_score'] * 100 * weights['informativeness']
        
        return float(score)
    
    def _get_quality_rating(self, score):
        """Get quality rating based on score"""
        if score >= 80:
            return "Excellent"
        elif score >= 70:
            return "Very Good"
        elif score >= 60:
            return "Good"
        elif score >= 50:
            return "Fair"
        else:
            return "Needs Improvement"
    
    def _rank_summaries(self, results):
        """Rank summaries based on different metrics"""
        rankings = {}
        
        # Overall score ranking
        overall_scores = {name: res['overall_score'] for name, res in results.items()}
        rankings['overall'] = sorted(overall_scores.items(), key=lambda x: x[1], reverse=True)
        
        # ROUGE ranking
        rouge_scores = {
            name: res['rouge_scores']['rougeL']['f1'] 
            for name, res in results.items()
        }
        rankings['rouge'] = sorted(rouge_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Readability ranking
        readability_scores = {
            name: res['readability']['flesch_reading_ease'] 
            for name, res in results.items()
        }
        rankings['readability'] = sorted(readability_scores.items(), key=lambda x: x[1], reverse=True)
        
        return rankings
    
    def _create_comparison_matrix(self, results):
        """Create comparison matrix for visualization"""
        metrics = ['overall_score', 'rouge_f1', 'semantic_sim', 'readability', 'coherence']
        matrix = {}
        
        for name, res in results.items():
            matrix[name] = {
                'overall_score': res['overall_score'],
                'rouge_f1': res['rouge_scores']['rougeL']['f1'] * 100,
                'semantic_sim': res['semantic_similarity']['overall_similarity'] * 100,
                'readability': res['readability']['flesch_reading_ease'],
                'coherence': res['coherence']['coherence_score'] * 100
            }
        
        return matrix
    
    # Helper methods
    
    def _extract_simple_entities(self, text):
        """Extract capitalized words as simple entity approximation"""
        words = word_tokenize(text)
        entities = set()
        for word in words:
            if word[0].isupper() and len(word) > 1:
                entities.add(word.lower())
        return entities
    
    def _count_syllables(self, word):
        """Approximate syllable count"""
        word = word.lower()
        vowels = 'aeiouy'
        syllable_count = 0
        previous_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not previous_was_vowel:
                syllable_count += 1
            previous_was_vowel = is_vowel
        
        # Adjust for silent e
        if word.endswith('e'):
            syllable_count -= 1
        
        # Every word has at least one syllable
        if syllable_count == 0:
            syllable_count = 1
        
        return syllable_count
    
    def _interpret_similarity(self, score):
        """Interpret semantic similarity score"""
        if score >= 0.8:
            return "Excellent semantic match"
        elif score >= 0.6:
            return "Good semantic match"
        elif score >= 0.4:
            return "Moderate semantic match"
        else:
            return "Low semantic match"
    
    def _interpret_readability(self, score):
        """Interpret Flesch Reading Ease score"""
        if score >= 80:
            return "Very easy to read"
        elif score >= 60:
            return "Easy to read"
        elif score >= 50:
            return "Fairly easy to read"
        elif score >= 30:
            return "Difficult to read"
        else:
            return "Very difficult to read"
    
    def _interpret_coherence(self, score):
        """Interpret coherence score"""
        if score >= 0.7:
            return "Highly coherent"
        elif score >= 0.5:
            return "Moderately coherent"
        else:
            return "Low coherence - may lack flow"
    
    def _interpret_compression(self, ratio):
        """Interpret compression ratio"""
        if ratio < 0.2:
            return "Highly compressed"
        elif ratio < 0.4:
            return "Well compressed"
        elif ratio < 0.6:
            return "Moderately compressed"
        else:
            return "Lightly compressed"
    
    def _interpret_informativeness(self, score):
        """Interpret informativeness score"""
        if score >= 0.7:
            return "Highly informative"
        elif score >= 0.5:
            return "Moderately informative"
        else:
            return "Low information density"
    
    def _interpret_redundancy(self, score):
        """Interpret redundancy score"""
        if score >= 0.7:
            return "High redundancy - repetitive content"
        elif score >= 0.5:
            return "Moderate redundancy"
        else:
            return "Low redundancy - diverse content"
    
    def _interpret_diversity(self, score):
        """Interpret lexical diversity score"""
        if score >= 0.7:
            return "High lexical diversity"
        elif score >= 0.5:
            return "Moderate lexical diversity"
        else:
            return "Low lexical diversity - repetitive vocabulary"
    
    def generate_report(self, evaluation, format='text'):
        """
        Generate human-readable evaluation report
        
        Args:
            evaluation (dict): Evaluation results
            format (str): Output format ('text' or 'html')
            
        Returns:
            str: Formatted report
        """
        if format == 'text':
            return self._generate_text_report(evaluation)
        elif format == 'html':
            return self._generate_html_report(evaluation)
        else:
            return str(evaluation)
    
    def _generate_text_report(self, evaluation):
        """Generate text format report"""
        report = []
        report.append("="*80)
        report.append("SUMMARY EVALUATION REPORT")
        report.append("="*80)
        
        # Overall Score
        report.append(f"\n📊 Overall Quality Score: {evaluation['overall_score']:.2f}/100")
        report.append(f"Rating: {evaluation['quality_rating']}")
        
        # ROUGE Scores
        report.append(f"\n📈 ROUGE Scores:")
        for metric, scores in evaluation['rouge_scores'].items():
            report.append(f"  {metric.upper()}:")
            report.append(f"    Precision: {scores['precision']:.3f}")
            report.append(f"    Recall: {scores['recall']:.3f}")
            report.append(f"    F1: {scores['f1']:.3f}")
        
        # Semantic Similarity
        report.append(f"\n🔍 Semantic Analysis:")
        sem = evaluation['semantic_similarity']
        report.append(f"  Similarity Score: {sem['overall_similarity']:.3f}")
        report.append(f"  {sem['interpretation']}")
        
        # Coverage
        report.append(f"\n📋 Coverage:")
        cov = evaluation['coverage']
        report.append(f"  Content Coverage: {cov['content_coverage']:.1%}")
        report.append(f"  Entity Coverage: {cov['entity_coverage']:.1%}")
        
        # Readability
        report.append(f"\n📖 Readability:")
        read = evaluation['readability']
        report.append(f"  Flesch Reading Ease: {read['flesch_reading_ease']:.2f}")
        report.append(f"  {read['interpretation']}")
        
        # Coherence
        report.append(f"\n🔗 Coherence:")
        coh = evaluation['coherence']
        report.append(f"  Coherence Score: {coh['coherence_score']:.3f}")
        report.append(f"  {coh['interpretation']}")
        
        # Compression
        report.append(f"\n📦 Compression:")
        comp = evaluation['compression_ratio']
        report.append(f"  Ratio: {comp['compression_ratio']:.1%}")
        report.append(f"  {comp['interpretation']}")
        
        report.append("\n" + "="*80)
        
        return "\n".join(report)
    
    def _generate_html_report(self, evaluation):
        """Generate HTML format report"""
        # This could be expanded for a web interface
        html = f"""
        <div class="evaluation-report">
            <h2>Summary Evaluation Report</h2>
            <div class="overall-score">
                <h3>Overall Score: {evaluation['overall_score']:.2f}/100</h3>
                <p>Rating: {evaluation['quality_rating']}</p>
            </div>
            <!-- Add more HTML formatting as needed -->
        </div>
        """
        return html