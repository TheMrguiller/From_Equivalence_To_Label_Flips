from openai import OpenAI

class LLMGenerator:
    def __init__(self, api_key: str, model_name: str, api_url: str = None):
        """
        Initializes the LLM generator with the OpenAI client.
        
        :param api_key: Your OpenAI or compatible API key.
        :param model_name: The name of the model to use (e.g., 'gpt-4o', 'llama3').
        :param api_url: The base URL of the API, useful for local models or custom endpoints.
        """
        self.api_key = api_key
        self.model_name = model_name
        self.api_url = api_url
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_url
        )

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
        """
        Generates a response from the LLM based on a system and user prompt.
        
        :param system_prompt: The system instruction block context.
        :param user_prompt: The user's input/query.
        :param temperature: Sampling temperature for generation.
        :return: The generated text response as a string.
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature
        )
        return response.choices[0].message.content


class LLMGeneratorLogprobs:
    def __init__(self, api_key: str, model_name: str, api_url: str = None):
        self.api_key = api_key
        self.model_name = model_name
        self.api_url = api_url
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_url
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> tuple[str, list]:
        """
        Generates a response from the LLM and returns both the text and the top logprobs.
        Temperature is set to 0.0 by default for reliable probability distributions.
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature,
            logprobs=True,
            top_logprobs=20
        )
        
        content = response.choices[0].message.content
        
        # We return token-level logprobs for the generated completion.
        top_logprobs = []
        if response.choices[0].logprobs and response.choices[0].logprobs.content:
            top_logprobs = response.choices[0].logprobs.content
            
        return content, top_logprobs