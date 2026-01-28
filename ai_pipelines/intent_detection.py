# ai_pipelines/intent_detection.py
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

# --- Configuration (MUST MATCH TRAINING) ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'intent_model.pth')
MODEL_NAME = "bert-base-uncased"
NUM_LABELS = 4 # Order, Sales, Support, Greeting
INTENT_LABELS = ['Order_Tracking', 'Sales_Inquiry', 'Technical_Support', 'Greeting']

# Set device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = None
tokenizer = None

def load_intent_model():
    """Loads the fine-tuned intent model once into memory."""
    global model, tokenizer
    if model is None:
        # Load logic is the same as sentiment_analysis.py
        try:
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
            checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

            model.to(DEVICE)
            model.eval()
            print("✅ Intent Model loaded successfully.")
        except Exception as e:
            print(f"❌ Error loading intent model: {e}")
            raise RuntimeError("Failed to load intent model. Check MODEL_PATH.")

def predict(text: str) -> str:
    """Predicts the intent of the input text."""
    if model is None: load_intent_model()
        
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    return INTENT_LABELS[prediction]

load_intent_model()