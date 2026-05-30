# import sys
# import pathlib
# sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.utils.llm import LLMGenerator
from typing import Literal
import re
from concurrent.futures import ThreadPoolExecutor

class SentimentAnalysisLLM:

    def __init__(self, llm_generator: LLMGenerator):
        self.llm_generator = llm_generator
        self.system_prompt = (
            "You are an expert linguist specialized in sentiment analysis. "
            "Your task is to determine whether the sentiment of a given text is Positive or Negative. "
            "Respond with 'Positive' if the sentiment is clearly favorable, and 'Negative' if it is clearly unfavorable. "
            "Do not provide any explanation or additional text—only respond with 'Positive' or 'Negative'."
        )

        self.fewshot = (
            "## Few-shot examples:\n"
            
            # 1. Clearly positive sentiment
            "Text: The customer service was outstanding and exceeded all my expectations.\n"
            "Response: Positive\n"
            
            # 2. Clearly negative sentiment
            "Text: The product stopped working after two days and support was unhelpful.\n"
            "Response: Negative\n"
            
            # 3. Positive with subtle phrasing
            "Text: I was pleasantly surprised by how well the app performs.\n"
            "Response: Positive\n"
            
            # 4. Negative with implicit dissatisfaction
            "Text: It’s disappointing that the update introduced more bugs than improvements.\n"
            "Response: Negative\n"
            
            # 5. Mixed content but overall positive
            "Text: Although the setup took some time, the final results are absolutely worth it.\n"
            "Response: Positive\n"
            
            # 6. Mixed content but overall negative
            "Text: The design looks nice, but the constant crashes make it unusable.\n"
            "Response: Negative\n"
        )


    def _postprocess_response(self, response: str) -> str:
        if not response:
            return "None"
        
        # Normalize
        response = response.strip().lower()
        
        # Extract first meaningful token (avoid matching substrings like "yesterday")
        match = re.search(r'\b(positive|negative)\b', response)
        
        if match:
            if match.group(1).lower() == "positive":
                return 1
            if match.group(1).lower() == "negative":
                return 0
        return "None"
        
    def predict(self, text: str, type:Literal["zero-shot", "few-shot"]) -> str:
        # This is a placeholder implementation. In a real implementation, you would
        # use the LLM to generate a new version of the text that preserves its meaning.
        prompt = self.system_prompt
        if type == "few-shot":
            prompt += "\n\n" + self.fewshot
        user_prompt = f"Text: {text}"
        response = self.llm_generator.generate(system_prompt=prompt, user_prompt=user_prompt)
        return self._postprocess_response(response)
    def predict_batch(self, texts1: list[str],type:Literal["zero-shot", "few-shot"],batch_size: int) -> list[str]:
        # Use threading to parallelize predictions for batch processing
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(lambda text: self.predict(text, type=type), texts1))
        return results
    

# from dotenv import load_dotenv
# load_dotenv()
# import os
# if __name__ == "__main__":
#     api_key = os.getenv("API_KEY")
#     url_llm = os.getenv("URL_LLM")
#     model_name = os.getenv("MODEL_NAME")
#     llm_generator = LLMGenerator(
#         api_url=url_llm,
#         model_name=model_name,
#         api_key=api_key
#     )
#     sentiment_analysis_llm = SentimentAnalysisLLM(llm_generator)
#     text1 = "I love this product! It has changed my life for the better."
#     result = sentiment_analysis_llm.predict(text=text1, type="few-shot")
#     print(f"Sentiment: {'Positive' if result == 1 else 'Negative'}")
#     texts1 = [
#         "I love this product! It has changed my life for the better.",
#         "I hate this service. It’s the worst experience I’ve ever had.",
#         "The movie was fantastic, I enjoyed every moment of it.",
#         "The food was terrible and the staff was rude.",
#         "The app is pretty good, but it has some bugs that need fixing."
#     ]
    
#     results = sentiment_analysis_llm.predict_batch(texts1=texts1, type="few-shot")
#     for text, result in zip(texts1, results):
#         print(f"Text: {text}\nSentiment: {'Positive' if result == 1 else 'Negative'}\n")