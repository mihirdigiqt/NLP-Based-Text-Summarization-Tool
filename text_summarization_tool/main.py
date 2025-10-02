# main.py
"""
Main application for the Text Summarization Tool
Provides command-line interface and API for text summarization
"""

import argparse
import json
from pathlib import Path
from utils.preprocessor import TextPreprocessor
from summarizer.hybrid_summarizer import HybridSummarizer
from config import Config


class TextSummarizationTool:
    """
    Main class for the text summarization application
    Provides easy-to-use interface for all summarization features
    """
    
    def __init__(self):
        """Initialize the summarization tool"""
        print("🚀 Initializing Text Summarization Tool...")
        print("📥 Loading models... (this may take a moment)")
        
        self.preprocessor = TextPreprocessor(Config.LANGUAGE)
        self.summarizer = HybridSummarizer(self.preprocessor)
        
        print("✅ Tool ready!")
    
    def summarize_text(self, text, method="auto", ratio=0.3, 
                       detailed=False, **kwargs):
        """
        Summarize input text
        
        Args:
            text (str): Text to summarize
            method (str): Summarization method
            ratio (float): Summary ratio for extractive methods
            detailed (bool): Whether to include detailed analysis
            **kwargs: Additional arguments
            
        Returns:
            dict: Summarization results
        """
        if detailed:
            return self.summarizer.comprehensive_analysis(
                text, 
                summary_method=method,
                ratio=ratio,
                **kwargs
            )
        else:
            return self.summarizer.summarize(
                text,
                method=method,
                ratio=ratio,
                **kwargs
            )
    
    def summarize_file(self, file_path, **kwargs):
        """
        Summarize text from a file
        
        Args:
            file_path (str): Path to text file
            **kwargs: Additional arguments
            
        Returns:
            dict: Summarization results
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return self.summarize_text(text, **kwargs)
    
    def batch_summarize(self, texts, **kwargs):
        """
        Summarize multiple texts
        
        Args:
            texts (list): List of texts to summarize
            **kwargs: Additional arguments
            
        Returns:
            list: List of summarization results
        """
        results = []
        for i, text in enumerate(texts):
            print(f"Processing text {i+1}/{len(texts)}...")
            result = self.summarize_text(text, **kwargs)
            results.append(result)
        
        return results
    
    def print_results(self, results, detailed=False):
        """
        Pretty print results
        
        Args:
            results (dict): Results to print
            detailed (bool): Whether to print detailed information
        """
        print("\n" + "="*80)
        print("📝 SUMMARIZATION RESULTS")
        print("="*80)
        
        if "summary" in results and isinstance(results["summary"], dict):
            # Comprehensive analysis results
            summary_data = results["summary"]
            print(f"\n🎯 Summary ({summary_data['method_used']}):")
            print("-" * 80)
            print(summary_data["summary"])
            print("-" * 80)
            print(f"Original: {summary_data['original_length']} words")
            print(f"Summary: {summary_data['summary_length']} words")
            print(f"Compression: {summary_data['compression_ratio']:.1%}")
            
            if detailed and "insights" in results:
                insights = results["insights"]
                
                print("\n🔑 Top Keywords:")
                for keyword, score in insights["keywords"][:5]:
                    print(f"  • {keyword}: {score:.3f}")
                
                print("\n💭 Sentiment Analysis:")
                sent = insights["sentiment"]
                print(f"  • Overall: {sent['sentiment']}")
                print(f"  • Polarity: {sent['polarity']:.3f}")
                print(f"  • {sent['interpretation']}")
                
                print("\n📊 Main Topics:")
                for topic in insights["topics"]:
                    print(f"  • Topic {topic['topic_id']}: {topic['description']}")
                
                if insights["entities"]:
                    print("\n🏷️  Named Entities:")
                    for entity_type, entities in list(insights["entities"].items())[:3]:
                        print(f"  • {entity_type}: {', '.join(entities[:5])}")
                
                if "recommendations" in results:
                    print("\n💡 Recommendations:")
                    for rec in results["recommendations"]:
                        print(f"  • {rec}")
        else:
            # Simple summary results
            print(f"\n🎯 Summary:")
            print("-" * 80)
            print(results.get("summary", results))
        
        print("\n" + "="*80)


def main():
    """Main function for command-line interface"""
    parser = argparse.ArgumentParser(
        description="Professional NLP-Based Text Summarization Tool"
    )
    
    parser.add_argument(
        "input",
        help="Input text or path to text file"
    )
    
    parser.add_argument(
        "--method",
        choices=["auto", "extractive", "abstractive", "hybrid"],
        default="auto",
        help="Summarization method (default: auto)"
    )
    
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.3,
        help="Summary ratio for extractive methods (default: 0.3)"
    )
    
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Include detailed analysis and insights"
    )
    
    parser.add_argument(
        "--output",
        help="Output file path (JSON format)"
    )
    
    parser.add_argument(
        "--file",
        action="store_true",
        help="Treat input as file path"
    )
    
    args = parser.parse_args()
    
    # Initialize tool
    tool = TextSummarizationTool()
    
    # Process input
    if args.file or Path(args.input).is_file():
        results = tool.summarize_file(
            args.input,
            method=args.method,
            ratio=args.ratio,
            detailed=args.detailed
        )
    else:
        results = tool.summarize_text(
            args.input,
            method=args.method,
            ratio=args.ratio,
            detailed=args.detailed
        )
    
    # Display results
    tool.print_results(results, detailed=args.detailed)
    
    # Save to file if requested
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()