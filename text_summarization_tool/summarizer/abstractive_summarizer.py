# summarizer/abstractive_summarizer.py
"""
Abstractive summarization using transformer-based models
Generates new sentences that capture the essence of the text
"""

import torch
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
    pipeline
)
from config import Config


class AbstractiveSummarizer:
    """
    Implements abstractive summarization using state-of-the-art transformer models
    Generates human-like summaries by creating new sentences
    """
    
    def __init__(self, model_name=Config.ABSTRACTIVE_MODEL):
        """
        Initialize the abstractive summarizer
        
        Args:
            model_name (str): Name of the pre-trained model to use
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize model and tokenizer
        if "bart" in model_name.lower():
            self.model = BartForConditionalGeneration.from_pretrained(
                model_name,
                cache_dir=Config.CACHE_DIR
            )
            self.tokenizer = BartTokenizer.from_pretrained(
                model_name,
                cache_dir=Config.CACHE_DIR
            )
        elif "t5" in model_name.lower():
            self.model = T5ForConditionalGeneration.from_pretrained(
                model_name,
                cache_dir=Config.CACHE_DIR
            )
            self.tokenizer = T5Tokenizer.from_pretrained(
                model_name,
                cache_dir=Config.CACHE_DIR
            )
        
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
    
    def summarize(self, text, max_length=200, min_length=50, 
                  num_beams=4, length_penalty=2.0, 
                  early_stopping=True):
        """
        Generate abstractive summary
        
        Args:
            text (str): Input text to summarize
            max_length (int): Maximum length of summary
            min_length (int): Minimum length of summary
            num_beams (int): Number of beams for beam search
            length_penalty (float): Length penalty for generation
            early_stopping (bool): Whether to stop early
            
        Returns:
            str: Generated summary
        """
        # Prepare input
        if "t5" in self.model_name.lower():
            text = "summarize: " + text
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        ).to(self.device)
        
        # Generate summary
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                early_stopping=early_stopping,
                no_repeat_ngram_size=3,  # Avoid repeating 3-grams
                temperature=0.7  # Control randomness
            )
        
        # Decode summary
        summary = self.tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        
        return summary
    
    def batch_summarize(self, texts, **kwargs):
        """
        Summarize multiple texts in batch
        
        Args:
            texts (list): List of texts to summarize
            **kwargs: Additional arguments for summarization
            
        Returns:
            list: List of summaries
        """
        summaries = []
        
        for text in texts:
            summary = self.summarize(text, **kwargs)
            summaries.append(summary)
        
        return summaries