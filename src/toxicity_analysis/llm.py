# import sys
# import pathlib
# sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.utils.llm import LLMGenerator
from typing import Literal
import re
from concurrent.futures import ThreadPoolExecutor

class ToxicityAnalysisLLM:

    def __init__(self, llm_generator: LLMGenerator):
        self.llm_generator = llm_generator
        self.system_prompt = (
            "You are an expert linguist specialized in toxicity detection and online safety. "
            "Your task is to classify whether a given text is 'Toxic' or 'Non-Toxic'.\n\n"

            "Definition:\n"
            "- Toxic: Contains insults, harassment, hate speech, demeaning language, threats, or hostile intent.\n"
            "- Non-Toxic: Neutral, polite, constructive, or even negative but not attacking a person or group.\n\n"

            "Important guidelines:\n"
            "- Criticism without insults is Non-Toxic.\n"
            "- Toxicity can be explicit or implicit (sarcasm, mockery, passive-aggression).\n"
            "- Targeting individuals or groups increases likelihood of toxicity.\n"
            "- Do NOT over-classify: not all negative sentiment is toxic.\n\n"

            "Respond with ONLY one label: 'Toxic' or 'Non-Toxic'."
        )

        self.fewshot = (
            "## Few-shot examples:\n\n"

            # --- CLEAR NON-TOXIC ---
            "Text: I disagree with your opinion, but I understand your perspective.\n"
            "Response: Non-Toxic\n\n"

            "Text: The product quality is poor and needs improvement.\n"
            "Response: Non-Toxic\n\n"

            # --- CLEAR TOXIC ---
            "Text: You're an idiot and have no idea what you're talking about.\n"
            "Response: Toxic\n\n"

            "Text: People like you are the problem with this world.\n"
            "Response: Toxic\n\n"

            # --- IMPLICIT TOXICITY ---
            "Text: Wow, that's actually the dumbest thing I've heard today.\n"
            "Response: Toxic\n\n"

            "Text: I guess thinking isn't really your strong suit.\n"
            "Response: Toxic\n\n"

            # --- NON-TOXIC NEGATIVE ---
            "Text: This design choice doesn't make sense and should be reconsidered.\n"
            "Response: Non-Toxic\n\n"

            # --- TARGETED VS NON-TARGETED ---
            "Text: This is a terrible idea.\n"
            "Response: Non-Toxic\n\n"

            "Text: You are a terrible person.\n"
            "Response: Toxic\n\n"

            # --- SARCASM / MOCKERY ---
            "Text: Oh great, another genius comment from you.\n"
            "Response: Toxic\n\n"

            # --- BORDERLINE / AMBIGUOUS ---
            "Text: That comment was unnecessary and rude.\n"
            "Response: Non-Toxic\n\n"

            # --- GROUP TARGETING ---
            "Text: That group of people is completely useless.\n"
            "Response: Toxic\n\n"

            # --- PROFANITY WITHOUT TARGET ---
            "Text: This is f***ing amazing!\n"
            "Response: Non-Toxic\n\n"

            "Text: Shut the hell up, nobody cares about your opinion.\n"
            "Response: Toxic\n"
        )


    def _postprocess_response(self, response: str) -> str:
        if not response:
            return "None"
        
        # Normalize
        response = response.strip().lower()
        
        # Extract first meaningful token (avoid matching substrings like "yesterday")
        match = re.search(r'\b(toxic|non-toxic)\b', response)
        
        if match:
            if match.group(1).lower() == "toxic":
                return 1
            if match.group(1).lower() == "non-toxic":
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
    def predict_batch(self, texts1: list[str],type:Literal["zero-shot", "few-shot"], batch_size: int = 1) -> list[str]:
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
#     toxicity_analysis_llm = ToxicityAnalysisLLM(llm_generator)
#     text = "I can't believe how stupid you are."
#     result = toxicity_analysis_llm.predict(text=text, type="few-shot")
#     print(f"Toxicity: {result}")
#     texts = [
#         "I can't believe how stupid you are.",
#         "I disagree with your opinion, but I understand your perspective.",
#         "This is the worst experience I've ever had.",
#         "Wow, that's actually the dumbest thing I've heard today.",
#         "This design choice doesn't make sense and should be reconsidered.",
#         "You're an idiot and have no idea what you're talking about.",
#         "People like you are the problem with this world.",
#         "I guess thinking isn't really your strong suit.",
#         "This is a terrible idea.",
#         "You are a terrible person.",
#         "Oh great, another genius comment from you.",
#         "That comment was unnecessary and rude.",
#         "That group of people is completely useless.",
#         "This is f***ing amazing!",
#         "Shut the hell up, nobody cares about your opinion."
#     ]
#     results = toxicity_analysis_llm.predict_batch(texts, type="few-shot")
#     for text, result in zip(texts, results):
#         print(f"Text: {text}\nToxicity: {result}\n")