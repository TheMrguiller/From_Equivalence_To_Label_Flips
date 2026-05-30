from typing import List, Dict, Any, Literal
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from tqdm import tqdm
from detoxify import Detoxify
from torch.nn.functional import softmax
"""
This module contains implementations of various toxicity detection metrics.

Supported models and tools:
---------------------------

1. "textdetox/xlmr-large-toxicity-classifier-v2"
   - PAN 2025 evaluation of ParaDetox

2. "s-nlp/roberta_toxicity_classifier"
   - ParaDetox benchmark

3. "unitary/toxic-bert"
   - Classic toxicity classifier

4. "unitary/unbiased-toxic-roberta"
   - Bias-mitigated toxicity classifier

5. "Xuhui/ToxDect-roberta-large"
   - Robust large-scale toxicity detection

6. "tomh/toxigen_roberta"
   - TOXIGEN benchmark classifier

8. Detoxify
   - Open-source toolkit for toxicity detection:
     https://github.com/unitaryai/detoxify
"""

class ToxicityMetricTransformers:

    def __init__(self, model_name=Literal["textdetox/xlmr-large-toxicity-classifier-v2", "s-nlp/roberta_toxicity_classifier",  "Xuhui/ToxDect-roberta-large", "tomh/toxigen_roberta"]):

        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = model
        self.tokenizer = tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> int:
        return self.predict_batch([text], batch_size=1)[0]
        
    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[int]:
        class1_probs = []

        # Process texts in batches
        for i in tqdm(range(0, len(texts), batch_size), desc="Computing Toxicity", total=(len(texts) + batch_size - 1) // batch_size):
            batch_texts = texts[i:i+batch_size]

            # Tokenize batch
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Inference
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = softmax(logits, dim=-1)  # Convert logits to probabilities
                batch_class1_probs = probs[:, 1]  # Extract probability of class 1

            # Get binary predictions (1 if toxicity probability > 0.5, else 0)
            predictions = (batch_class1_probs > 0.5).int()
            # Collect results
            class1_probs.extend(predictions.cpu().tolist())

        return class1_probs

class ToxicityMetricDetoxify:
    def __init__(self, model_name=Literal["original", "unbiased"]):
        self.model = Detoxify(model_name)

    def predict(self, text: str) -> int:
        return self.predict_batch([text], batch_size=1)[0]

    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[int]:
        predictions = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Computing Detoxify Predictions", total=(len(texts) + batch_size - 1) // batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_preds = self.model.predict(batch_texts)
            for j in range(len(batch_preds["toxicity"])):
                predictions.append(1 if batch_preds["toxicity"][j] > 0.5 else 0)
        return predictions


if __name__ == "__main__":
    # Example usage
    texts = [
        "I love this product! It's amazing.",
        "This is the worst experience I've ever had.",
        "You are an idiot and should die."
    ]
    model_names = [
        "textdetox/xlmr-large-toxicity-classifier-v2",
        "s-nlp/roberta_toxicity_classifier",
        "Xuhui/ToxDect-roberta-large",
        "tomh/toxigen_roberta"
    ]
    for model_name in model_names:
        print(f"Testing model: {model_name}")
        toxicity_metric = ToxicityMetricTransformers(model_name=model_name)
        predictions = toxicity_metric.predict_batch(texts, batch_size=2)
        print(f"Predictions for {model_name}: {predictions}")
    
    model_names = ["original","unbiased"]
    for model_name in model_names:
        print(f"Testing Detoxify model: {model_name}")
        detoxify_metric = ToxicityMetricDetoxify(model_name=model_name)
        predictions = detoxify_metric.predict_batch(texts, batch_size=2)
        print(f"Predictions for Detoxify {model_name}: {predictions}")