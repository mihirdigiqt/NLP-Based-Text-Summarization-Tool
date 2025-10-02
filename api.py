from main import TextSummarizationTool

# Initialize
tool = TextSummarizationTool()

# Simple summarization
result = tool.summarize_text("Your text here")
print(result['summary']['summary'])

# Detailed analysis
result = tool.summarize_text("Your text", detailed=True)
tool.print_results(result, detailed=True)