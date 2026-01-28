# This file contains REAL AI implementation using Hugging Face Transformers.

import random
from transformers import pipeline

# --- Core AI Pipeline Classes ---

class SpamFilterPipeline:
    """
    Uses a pre-trained model to detect spam.
    Model: 'mrm8488/bert-tiny-finetuned-sms-spam-detection'
    This model was specifically trained on SMS spam data.
    """
    def __init__(self):
        print("⏳ Loading Spam Model (BERT-Tiny)...")
        try:
            # Load a tiny, fast BERT model fine-tuned for spam
            self.model = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-sms-spam-detection")
            print("✅ Spam Model Loaded!")
        except Exception as e:
            print(f"❌ Error loading Spam model: {e}")
            self.model = None

    def predict(self, text: str) -> str:
        """Predicts if the text is 'Spam' or 'Not Spam' using BERT."""
        if not self.model:
            return "Not Spam" # Fallback if model fails
            
        # The model returns something like [{'label': 'LABEL_1', 'score': 0.99}]
        # LABEL_1 usually corresponds to SPAM in this specific model
        result = self.model(text)[0]
        label = result['label']
        score = result['score']
        
        # Threshold logic: Only call it spam if the AI is confident
        if label == 'LABEL_1' and score > 0.7:
            return "Spam"
        return "Not Spam"

class SentimentAnalysisPipeline:
    """
    Uses 'DistilBERT' to detect sentiment (Positive/Negative).
    Model: 'distilbert-base-uncased-finetuned-sst-2-english'
    """
    def __init__(self):
        print("⏳ Loading Sentiment Model (DistilBERT)...")
        try:
            # This downloads the model (~260MB) the first time you run it.
            self.model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
            print("✅ Sentiment Model Loaded!")
        except Exception as e:
            print(f"❌ Error loading Sentiment model: {e}")
            self.model = None

    def predict(self, text: str) -> str:
        """Predicts sentiment: Very Negative, Negative, Neutral, Positive."""
        if not self.model:
            return "Neutral"

        result = self.model(text)[0]
        label = result['label'] # 'POSITIVE' or 'NEGATIVE'
        score = result['score'] # Confidence (0.0 to 1.0)

        # Map the binary result to our 4 categories based on confidence
        if label == 'NEGATIVE':
            if score > 0.98:
                return "Very Negative"
            else:
                return "Negative"
        else: # POSITIVE
            if score > 0.98:
                return "Very Positive"
            else:
                return "Positive"
        
class PostGeneratorPipeline:
    """
    Still a Mock for now (We will upgrade this to Gemini API in Phase 2).
    """
    def __init__(self):
        print("🤖 Post Generator initialized (Mock Mode)")

    def generate(self, prompt: str, length: str, platform: str) -> str:
        # Placeholder logic (We will replace this next!)
        base_content = f"✨ Here is a drafted post for {platform} about '{prompt}'. "
        if length == "short":
            base_content += "It is short and catchy! #Update"
        else:
            base_content += "It includes detailed information and engaging questions to drive comments. #Discussion #Insights"
        return base_content