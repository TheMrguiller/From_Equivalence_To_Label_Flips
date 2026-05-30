# siebert/sentiment-roberta-large-english
# #nlptown/bert-base-multilingual-uncased-sentiment
# cardiffnlp/twitter-roberta-base-sentiment-latest
# distilbert/distilbert-base-uncased-finetuned-sst-2-english
# # https://github.com/baidu/Senta
# https://github.com/yangheng95/PyABSA
# https://github.com/pysentimiento/pysentimiento

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Literal
import numpy as np
import torch

class SentimentAnalysisTransformer:
    def __init__(self, model_name:Literal["siebert/sentiment-roberta-large-english", "cardiffnlp/twitter-roberta-base-sentiment-latest", "distilbert/distilbert-base-uncased-finetuned-sst-2-english","yangheng/deberta-v3-large-absa-v1.1","finiteautomata/bertweet-base-sentiment-analysis"]):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model_name = model_name
        self.model.eval()  # Set the model to evaluation mode
        self.models_with_three_classes = ["cardiffnlp/twitter-roberta-base-sentiment-latest",
                                            "yangheng/deberta-v3-large-absa-v1.1",
                                            "finiteautomata/bertweet-base-sentiment-analysis"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_length = min(self.tokenizer.model_max_length, 512)
        
    def predict(self, text:str):
        if self.model_name in self.models_with_three_classes:
            return self._predict_three_classes(text)
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        inputs.to(self.device)
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=self.max_length)
        # Move inputs to the same device as the model
        for k in inputs:
            inputs[k] = inputs[k].to(self.device)
        outputs = self.model(**inputs)
        logits = outputs.logits.detach().cpu()
        predicted_class = logits.argmax().item()
        return predicted_class
    
    def _predict_three_classes(self, text:str):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=self.max_length)
        for k in inputs:
            inputs[k] = inputs[k].to(self.device)
        outputs = self.model(**inputs)
        logits = outputs.logits.detach().cpu()
        # The model outputs logits for three classes: negative, neutral, positive
        predicted_class = logits.argmax().item()  # 0: negative, 1: neutral, 2: positive
        # If predicted_class == 1 (neutral), we choose to select the second highest logit between negative and positive
        if predicted_class == 1:
            negative_logit = logits[0][0].item()
            positive_logit = logits[0][2].item()
            if negative_logit > positive_logit:
                predicted_class = 0  # negative
            else:
                predicted_class = 1  # positive
        if predicted_class == 2:
            predicted_class = 1  # positive
        return predicted_class

    def predict_batch(self, texts:List[str],batch_size:int=32):
        if self.model_name in self.models_with_three_classes:
            return self._predict_batch_three_classes(texts, batch_size)
        predictions = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = self.tokenizer(batch_texts, return_tensors="pt", truncation=True, padding=True, max_length=self.max_length)
            for k in inputs:
                inputs[k] = inputs[k].to(self.device)
            outputs = self.model(**inputs)
            logits = outputs.logits.detach().cpu()
            batch_predictions = logits.argmax(dim=1).tolist()
            predictions.extend(batch_predictions)
        return predictions
    
    def _predict_batch_three_classes(self, texts:List[str], batch_size:int=32):
        predictions = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = self.tokenizer(batch_texts, return_tensors="pt", truncation=True, padding=True, max_length=self.max_length)
            for k in inputs:
                inputs[k] = inputs[k].to(self.device)
            outputs = self.model(**inputs)
            logits = outputs.logits.detach().cpu()
            batch_predictions = []
            for logit in logits:
                predicted_class = logit.argmax().item()  # 0: negative, 1: neutral, 2: positive
                if predicted_class == 1:
                    negative_logit = logit[0].item()
                    positive_logit = logit[2].item()
                    if negative_logit > positive_logit:
                        predicted_class = 0  # negative
                    else:
                        predicted_class = 1  # positive
                if predicted_class == 2:
                    predicted_class = 1  # positive
                batch_predictions.append(predicted_class)
            predictions.extend(batch_predictions)
        return predictions
    

# from pyabsa import APCCheckpointManager

# class SentimentAnalysisPyABSA:
#     """This class uses the PyABSA library to perform sentiment analysis. It loads a pre-trained sentiment classifier and provides methods for predicting the sentiment of a single text or a batch of texts.
#     To make it work remember to install poetry run python -m spacy download en_core_web_sm
#     """
#     def __init__(self):
#         self.sentiment_classifier = APCCheckpointManager.get_sentiment_classifier(checkpoint='english',
#                                                                      auto_device=True  # False means load model on CPU
#                                                                      )
    
    
        
#     def predict(self, text:str):
#         result = self.sentiment_classifier.infer(text=text,
#                                         print_result=False,
#                                         ignore_error=False,
#                                         clear_input_samples=True)
#         probability = result["probs"][0]
#         # negative, neutral, positive
#         # Get the index of the highest probability
#         argmax_index = probability.argmax().item()
#         if argmax_index == 1:
#             # If the highest probability is for neutral, we check the second highest between negative and positive
#             negative_prob = probability[0].item()
#             positive_prob = probability[2].item()
#             if negative_prob > positive_prob:
#                 return 0  # negative
#             else:
#                 return 1  # positive
#         else:
#             if argmax_index == 2:
#                 return 1  # positive
    
#     def predict_batch(self, texts:List[str], batch_size:int=32):

#         results= []
#         for i in range(0, len(texts)):
#             text = texts[i]
#             result = self.predict(text)
#             results.append(result)
#         return None

# from pysentimiento import create_analyzer

# class SentimentAnalysisPySentimiento:
    
#     def __init__(self):
#         self.analyzer = create_analyzer(task="sentiment", lang="en")
    

#     def _post_process_probas(self, probas):
#         probas_array = np.array([probas["NEG"], probas["NEU"], probas["POS"]])
#         # negative, neutral, positive
#         # Get the index of the highest probability
#         argmax_index = probas_array.argmax().item()
#         if argmax_index == 1:
#             # If the highest probability is for neutral, we check the second highest between negative and positive
#             negative_prob = probas_array[0].item()
#             positive_prob = probas_array[2].item()
#             if negative_prob > positive_prob:
#                 return 0  # negative
#             else:
#                 return 1  # positive
#         else:
#             if argmax_index == 2:
#                 return 1  # positive
            
#     def predict(self, text:str):
#         result = self.analyzer.predict(text)
        
#         probas = result.probas
#         return self._post_process_probas(probas)

    
#     def predict_batch(self, texts:List[str], batch_size:int=32):
#         self.analyzer.batch_size = batch_size
#         results = self.analyzer.predict(texts)
#         for result in results:
#             probas = result.probas
#             yield self._post_process_probas(probas)

if __name__ == "__main__":
    models = [
        "siebert/sentiment-roberta-large-english",
        "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "yangheng/deberta-v3-large-absa-v1.1",
        "finiteautomata/bertweet-base-sentiment-analysis"
    ]
    for model_name in models:
        sa = SentimentAnalysisTransformer(model_name)
        text = "I love this product! It's amazing."
        prediction = sa.predict(text)
        print(f"Sentiment prediction for '{text}' using model '{model_name}': {prediction}")
   