# ai_pipelines/sentiment_analysis.py
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

# --- Configuration (MUST MATCH TRAINING) ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'sentiment_model.pth')
MODEL_NAME = "bert-base-uncased"
NUM_LABELS = 5
SENTIMENT_LABELS = ['Very Negative', 'Negative', 'Neutral', 'Positive', 'Very Positive']

# Set device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Global variables to hold the loaded model and tokenizer
model = None
tokenizer = None

def load_sentiment_model():
    """Loads the fine-tuned sentiment model once into memory."""
    global model, tokenizer
    
    if model is None:
        try:
            # 1. Initialize model architecture (needs to match the one used during training)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
            
            # 2. Load the trained weights (.pth file)
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME) 

            model.to(DEVICE)
            model.eval()
            print("✅ Sentiment Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading sentiment model: {e}")
            raise RuntimeError("Failed to load sentiment model. Check MODEL_PATH and file contents.")

def predict(text: str) -> str:
    """Predicts the sentiment of the input text."""
    if model is None:
        load_sentiment_model()
        
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    return SENTIMENT_LABELS[prediction]

# Load model immediately when this file is imported
load_sentiment_model()