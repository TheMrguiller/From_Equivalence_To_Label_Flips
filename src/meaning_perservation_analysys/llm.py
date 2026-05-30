import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.utils.llm import LLMGeneratorLogprobs as LLMGenerator
from typing import Literal
import re
from concurrent.futures import ThreadPoolExecutor
import math

class MeaningPerservationLLM:
    def __init__(self, llm_generator: LLMGenerator):
        self.llm_generator = llm_generator
        self.system_prompt = (
            "You are an expert linguist capable of accurately determining whether the meaning of a text is preserved after paraphrasing. "
            "Your task is to compare an original sentence with its paraphrased version and decide if they convey the same meaning. "
            "Respond with 'Yes' if the meaning is preserved, and 'No' if it is not. "
            "Output exactly one word: Yes or No."
        )

        self.fewshot = (
            "## Few-shot examples:\n"
            "Original: She completed the project ahead of the deadline.\n"
            "Paraphrased: She finished the project before it was due.\n"
            "Response: Yes\n"
            "Original: He didn't enjoy the movie.\n"
            "Paraphrased: He enjoyed the movie.\n"
            "Response: No\n"
            "Original: The restaurant was so crowded that we had to wait for a table.\n"
            "Paraphrased: We couldn't get a table immediately because the restaurant was full.\n"
            "Response: Yes\n"
            "Original: The exam was extremely difficult.\n"
            "Paraphrased: The exam was somewhat difficult.\n"
            "Response: No\n"
            "Original: Due to heavy rain, the match was canceled.\n"
            "Paraphrased: The match was called off because it rained heavily.\n"
            "Response: Yes\n"
        )

    def _parse_label(self, content: str) -> str | None:
        if not content:
            return None

        matches = re.findall(r"\b(yes|no)\b", content, flags=re.IGNORECASE)
        if not matches:
            return None
        return matches[-1].lower()

    def _select_decisive_token(self, content: str, top_logprobs: list):
        label = self._parse_label(content)
        if not label or not top_logprobs:
            return None

        selected_token = None
        for token_obj in reversed(top_logprobs):
            token = token_obj.token.strip().lower()
            if token == label:
                selected_token = token_obj

        return selected_token

    def _postprocess_response(self, content: str, top_logprobs: list) -> float:
        """
        Returns P(Yes) from the last decisive Yes/No token only.
        This avoids contamination when reasoning models produce long traces.
        """
        decisive_obj = self._select_decisive_token(content, top_logprobs)

        if decisive_obj is not None:
            yes_prob = 0.0
            no_prob = 0.0
            for candidate in getattr(decisive_obj, "top_logprobs", []) or []:
                c_token = candidate.token.strip().lower()
                if c_token == "yes":
                    yes_prob += math.exp(candidate.logprob)
                if c_token == "no":
                    no_prob += math.exp(candidate.logprob)

            total = yes_prob + no_prob
            if total > 0:
                return yes_prob / total

            token_text = decisive_obj.token.strip().lower()
            if token_text == "yes":
                return 1.0
            if token_text == "no":
                return 0.0

        label = self._parse_label(content)
        if label == "yes":
            return 1.0
        if label == "no":
            return 0.0
        return 0.0
        
    def predict(self, text1: str, text2: str, type:Literal["zero-shot", "few-shot"]) -> float:
        prompt = self.system_prompt
        if type == "few-shot":
            prompt += "\n\n" + self.fewshot
        user_prompt = f"Original: {text1}\nParaphrased: {text2}\nAnswer:"
        
        # Keep completion very short to avoid exposing long reasoning traces.
        content, top_logprobs = self.llm_generator.generate(
            system_prompt=prompt,
            user_prompt=user_prompt,
        )
        
        # Return continuous P(Yes)
        return self._postprocess_response(content, top_logprobs)

    def predict_batch(self, texts1: list[str], texts2: list[str], type:Literal["zero-shot", "few-shot"], batch_size: int = 64) -> list[float]:
        # Las funciones ahora devuelven list[float] en lugar de list[str]
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            results = list(executor.map(lambda args: self.predict(*args, type=type), zip(texts1, texts2)))
        return results
    
from dotenv import load_dotenv
load_dotenv() 
import os       
if __name__ == "__main__":
    llm_generator = LLMGenerator(
        api_url=os.getenv("URL_LLM"),
        model_name=os.getenv("MODEL_NAME"),
        api_key=os.getenv("API_KEY")
    )
    meaning_preservation_llm = MeaningPerservationLLM(llm_generator)

    text1 = "She completed the project ahead of the deadline."
    text2 = "She finished the project before it was due."
    result = meaning_preservation_llm.predict(text1, text2, type="few-shot")
    print(f"Meaning preserved: {result}")
    texts1 = [
        "She completed the project ahead of the deadline.",
        "He didn't enjoy the movie.",
        "The restaurant was so crowded that we had to wait for a table.",
        "The exam was extremely difficult.",
        "Due to heavy rain, the match was canceled."
    ]
    texts2 = [
        "She finished the project before it was due.",
        "He enjoyed the movie.",
        "We couldn't get a table immediately because the restaurant was full.",
        "The exam was somewhat difficult.",
        "The match was called off because it rained heavily."
    ]
    batch_results = meaning_preservation_llm.predict_batch(texts1, texts2, type="few-shot")
    print(f"Batch results: {batch_results}")