# This file instantiates the AI pipeline classes and exposes them as objects.

from .pipelines import SpamFilterPipeline, SentimentAnalysisPipeline, PostGeneratorPipeline

# Instantiate the objects that will be imported in main_api.py and scheduler.py
spam_filter = SpamFilterPipeline()
sentiment_analysis = SentimentAnalysisPipeline()
post_generator = PostGeneratorPipeline()

# Note: The prints will run once when the server starts.
print("✅ AI Pipelines initialized (objects ready for use).")