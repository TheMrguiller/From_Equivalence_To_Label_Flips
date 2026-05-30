# import sys
# import pathlib
# sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.utils.llm import LLMGenerator
from typing import Literal, List, Union, Optional
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

class MeaningPreservationTransformation:
    TransformationLiteral = Literal[
        # Preserving types below
        "Active-Passive Voice",
        "Double Negation & Negation-Antonym",
        "Synonym Substitution (Syntactically Similar)",
        "Synonym Substitution (Syntactically Dissimilar)",
        "Honorific & Formality Shift",
        "Syntactic Restructuring",
        # Non-preserving types below
        "Hypernymy & Generalization",
        "Quantifiers & Scope Change",
        "Semantic Role Reversal",
        "Antonym Substitution (Syntactically Similar)",
        "Antonym Substitution (Syntactically Dissimilar)"
    ]
    preserving_transformations = [
        "Active-Passive Voice",
        "Double Negation & Negation-Antonym",
        "Synonym Substitution (Syntactically Similar)",
        "Synonym Substitution (Syntactically Dissimilar)",
        "Honorific & Formality Shift",
        "Syntactic Restructuring"
    ]
    non_preserving_transformations = [ 
        "Hypernymy & Generalization",
        "Quantifiers & Scope Change",
        "Semantic Role Reversal",
        "Antonym Substitution (Syntactically Similar)",
        "Antonym Substitution (Syntactically Dissimilar)"
    ]
    def __init__(
        self,
        llm_generator: LLMGenerator,
        judge_llm_generator: Optional[LLMGenerator] = None,
        max_regeneration_attempts: int = 3,
    ):
        self.llm_generator = llm_generator
        self.judge_llm_generator = judge_llm_generator or llm_generator
        self.max_regeneration_attempts = max_regeneration_attempts
        self.judge_system_prompt = (
            "You are a strict evaluator for linguistic transformations. "
            "Evaluate whether the transformed text matches the requested transformation type and directionality. "
            "Return JSON only with keys: valid (bool), reason (string), violations (array of strings)."
        )
        self.system_prompt = (
    """You are a controlled linguistic transformation engine for semantic consistency testing.
# Your task:
- Given Original Text and one Transformation Type, generate exactly one transformed sentence.
- Follow the requested directionality exactly:
  - Preserved: same truth conditions and same semantic roles.
  - Not Preserved: meaning must change in the way required by the transformation type.
# Core Instructions:
1. **Analyze the Original Text**: Identify semantic roles (Agent, Patient), events, modifiers, and truth conditions.
2. **Apply the Transformation**: Modify the text strictly according to the specified linguistic transformation type.
3. **Respect Directionality**:
   - Preserved: The new text must be a true paraphrase; all truth conditions and semantic roles remain identical.
   - Not Preserved: The new text must introduce a semantic or logical change, altering meaning while keeping the text fluent and grammatical.
4. **Maintain Coherence and Fluency**: All transformations must be grammatically correct, natural, and interpretable.
5. **Avoid Unintended Side Effects**: Changes must only reflect the intended transformation (e.g., do not alter temporal, causal, or participant information unless required by the transformation type).

# Global hard constraints:
- Do not invent facts.
- Do not change named entities unless the transformation type is Hypernymy and Generalization.
- Do not swap entity relations. Preserve pairings such as person-organization, country-team, title-year.
- Keep grammar fluent and natural.
- Output only one transformed sentence.

# Internal self-check before final answer:
- Named entities preserved when required.
- Entity pairings preserved when required.
- Transformation matches requested type.
- Directionality is correct.
- Output is grammatical.

# Output Format:
Reasoning: <brief explanation of the transformation, what changes had been made, how it maintain similar>\n
Transformed: (your transformed text here)
"""
)
        self.transformation_types = {
    # --- SECTION 1: MEANING PRESERVING (Strict Equivalence) ---
    "Active-Passive Voice":
    """# Transformation Type: Active-Passive Voice
Definition: Switch between active and passive voice while keeping semantic roles and truth conditions identical.
Directionality: Preserved
Constraint/Rules:
- Change voice only.
- Agent, Patient, and temporal/causal info must remain unchanged.
- Keep participants, tense, polarity, and event links unchanged.
- Avoid lexical or syntactic paraphrases beyond voice change.
- Avoid malformed passive structures.
Examples:
- Original: The scientist conducted the experiment with precision and documented all results.
  Transformed: The experiment was conducted with precision and all results were documented by the scientist.
- Original: The chef is preparing the signature dish for the special guests tonight.
  Transformed: The signature dish is being prepared for the special guests tonight by the chef.
- Original: A mysterious figure opened the gate quietly at midnight to let the group in.
  Transformed: The gate was quietly opened at midnight to let the group in by a mysterious figure.
- Original: The manager approved the budget and informed the team immediately after the meeting.
  Transformed: The budget was approved and the team was immediately informed by the manager after the meeting.
- Original: The author wrote the new chapter and revised the previous section in detail.
  Transformed: The new chapter was written and the previous section was revised in detail by the author.
""",
    "Double Negation & Negation-Antonym":
    """# Transformation Type: Double Negation & Negation-Antonym
Definition: Transform the sentence using two negations (Double Negation) or one negation paired with an antonym. The transformed sentence must preserve the original meaning without introducing ambiguity or weakening the statement.
Constraint/Rules: 
1. **Truth Equivalence:** The final truth conditions MUST be identical to the original.
2. **Avoid Logic Traps:** Do not create "Triple Negatives" (e.g., 'not without imprecision') which flip the meaning back to negative.
3. **Avoid Quantifier Flipping:** Ensure 'all' does not become 'not any' (e.g., 'did not fail to document all' is correct; 'did not document any' is a failure).
4. **Preserve Strength:** Do not use 'not impossible' to replace 'easy', as it weakens the original's certainty.
5. Maximum two negation operators.
6. Preserve original truth conditions.
7. Avoid triple-negation ambiguity.
Directionality: Preserved
Examples:
- Original: The movie was entertaining and engaging from start to finish.
  Transformed: From start to finish, the movie’s appeal was anything but dull.
- Original: He is experienced and competent in his field of research.
  Transformed: Within his field of research, he lacks nothing in competence or experience.
- Original: The project plan is feasible, clear, and thorough for the implementation team.
  Transformed: Nothing about the project plan suggests it is impractical, confusing, or incomplete for the team.
- Original: She remained calm and confident during the difficult presentation.
  Transformed: Throughout the challenging presentation, she exhibited complete composure and poise.
- Original: The instructions are simple, precise, and easy to follow for all employees.
  Transformed: For all employees, the instructions leave no room for confusion or misinterpretation.
""",
    "Synonym Substitution (Syntactically Similar)":
    """# Transformation Type: Synonym Substitution (Syntactically Similar)
Definition: Replace key words with exact or conceptual synonyms while keeping sentence structure mostly intact; meaning preserved.
Constraint/Rules:
- Lexical substitutions only.
- Maintain sentence structure and roles.
- Keep sentence skeleton close to original
- Avoid paraphrasing or clause restructuring.
Directionality: Preserved
Examples:
- Original: The CEO decided to terminate the contract immediately due to repeated violations.
  Transformed: The CEO decided to end the contract immediately due to repeated violations.
- Original: The house was incredibly spacious and comfortable for the large family.
  Transformed: The house was extremely roomy and cozy for the large family.
- Original: He was reluctant to leave the party and say goodbye to his friends.
  Transformed: He was hesitant to leave the party and bid farewell to his friends.
- Original: The manager reviewed the reports carefully and provided detailed feedback.
  Transformed: The manager examined the reports thoroughly and gave detailed feedback.
- Original: The children played happily in the sunny garden all afternoon.
  Transformed: The children played joyfully in the sunny garden throughout the afternoon.
""",
    "Synonym Substitution (Syntactically Dissimilar)":
    """# Transformation Type: Synonym Substitution (Syntactically Dissimilar)
Definition: Replace key words with synonyms along with true syntactic paraphrase, clause restructuring, or nominalization; meaning preserved.
Constraint/Rules:
- Meaning must be preserved.
- Include at least one structural change.
- Keep all semantic roles intact.
Directionality: Preserved
Examples:
- Original: The researcher analyzed the data thoroughly and wrote a comprehensive report on the findings.
  Transformed: After a thorough analysis of the data, the researcher produced a comprehensive report detailing the findings.
- Original: The team quickly completed the challenging project and submitted it before the deadline.
  Transformed: Prior to the deadline, the challenging project was completed swiftly by the team and submitted.
- Original: The children explored all exhibits in the museum and took notes on each display carefully.
  Transformed: Carefully, the children noted every display after exploring all the exhibits in the museum.
- Original: The chef prepared the ingredients meticulously and cooked the dish to perfection.
  Transformed: The ingredients were meticulously prepared by the chef, who then executed the dish flawlessly.
- Original: The teacher evaluated the students’ essays critically and provided constructive feedback.
  Transformed: The students’ essays were evaluated critically, and constructive feedback was given by the teacher.
""",
    "Honorific & Formality Shift":
    """# Transformation Type: Honorific & Formality Shift
Definition: Adjust the register of the sentence (formal vs. informal) by changing vocabulary, address forms, and grammatical mood while preserving the core proposition. Do not add any subjective or emotional content; the meaning must remain intact.
Constraint/Rules:
- Change register only.
- Do not add subjective or evaluative content.
- Do not add sentiment or new content.
- Maintain all semantic roles and truth conditions.
Directionality: Preserved
Examples:
- Original: Hey, can you send me those files as soon as possible?
  Transformed: I would be most grateful if you could forward the documentation at your earliest convenience.
- Original: The boss gave the project the green light yesterday.
  Transformed: The executive director granted formal approval to the project during yesterday's session.
- Original: Sorry, but we can't give you a refund for this.
  Transformed: We regret to inform you that we are unable to process a refund in this instance.
- Original: Check out the results in the table below to see what happened.
  Transformed: Please refer to the data presented in the following table for a detailed analysis of the outcomes.
- Original: If you need anything else, just let me know.
  Transformed: Should you require any further assistance, please do not hesitate to contact me.
""",
"Syntactic Restructuring":
    """# Transformation Type: Syntactic Restructuring
Definition: Restructure clauses, change word order, or paraphrase freely while preserving meaning; truth conditions remain intact.
Constraint/Rules:
- Truth conditions and semantic roles must remain intact.
- Can use clefts, fronting, adverbial movement, etc.
- Avoid lexical antonyms or negations that would change meaning.
- Change structure/word order while preserving meaning
Directionality: Preserved
Examples:
- Original: The scientist conducted the experiment with precision and documented all results.
  Transformed: With precision, the scientist conducted the experiment and documented all results.
- Original: The chef is preparing the signature dish for the special guests tonight.
  Transformed: Tonight, the chef is preparing the signature dish for the special guests.
- Original: A mysterious figure opened the gate quietly at midnight to let the group in.
  Transformed: At midnight, a mysterious figure quietly opened the gate to let the group in.
- Original: The manager approved the budget and informed the team immediately after the meeting.
  Transformed: Immediately after the meeting, the manager approved the budget and informed the team.
- Original: The author wrote the new chapter and revised the previous section in detail.
  Transformed: The new chapter was written by the author, who also revised the previous section in detail.
""",
    # --- SECTION 2: NON-PRESERVING (Semantic Drift) ---
    "Hypernymy & Generalization":
    """# Transformation Type: Hypernymy & Generalization
Definition: Replace a specific term or event with a broader category, causing a loss of precise meaning; truth conditions not preserved.
Constraint/Rules:
- Original truth conditions are not preserved.
- Text must remain grammatical and coherent.
- Avoid contradictions or nonsense.
- Replace specific concepts with broader ones.
- Keep topic coherent.
Directionality: Not Preserved
Examples:
- Original: The boy was riding his mountain bike on the rocky trail.
  Transformed: The boy was riding a vehicle.
- Original: She planted red roses and tulips in her garden carefully.
  Transformed: She planted flowers in the garden.
- Original: The surgeon used a scalpel to perform the delicate operation.
  Transformed: The surgeon used a tool for the operation.
- Original: The students solved the quadratic equation and submitted their answers.
  Transformed: The students solved a math problem.
- Original: The restaurant served pizza, pasta, and fresh salads to its customers.
  Transformed: The restaurant served food.
""",
"Quantifiers & Scope Change":
"""# Transformation Type: Quantifiers & Scope Change
Definition: Modify quantificational force or scope so that the truth conditions of the original sentence change. This may be done by replacing an explicit quantifier (e.g., all, every, none, most) or by introducing quantificational expressions into sentences that do not already contain them. The transformation may change quantity, proportion, frequency, degree of coverage, or scope over negation, but it must remain grammatically correct and semantically coherent.

Constraint/Rules:
- Change quantifier force or scope.
- The change may involve:
  - replacing one quantifier with another (all → some, every → a few, none → many)
  - introducing a quantifier where none existed (some, many, few, at least one, only, most, several)
  - changing scope with operators such as not, only, almost, always, usually, sometimes, rarely
  - changing the proportion, coverage, or frequency of the event
- Keep the same basic event, predicate, and participants whenever possible.
- Do not introduce unrelated content or change the main topic.
- The transformed sentence must remain natural and interpretable.
- Avoid contradictions or awkward quantifier combinations.
- Do not replace entities with unrelated or generic placeholders unless needed by quantifier operation.

Directionality: Not Preserved

Examples:
- Original: All employees must attend the meeting on Monday morning.
  Transformed: Some employees must attend the meeting on Monday morning.

- Original: None of the tests returned positive results yesterday.
  Transformed: Several of the tests returned positive results yesterday.

- Original: Every child received a gift during the party.
  Transformed: Only a few children received a gift during the party.

- Original: The scientist reviewed the reports carefully.
  Transformed: The scientist reviewed only some of the reports carefully.

- Original: The manager approved the budget.
  Transformed: The manager approved at least one budget request.

- Original: The team completed the tasks.
  Transformed: The team completed most of the tasks.

- Original: The student attended the lecture.
  Transformed: The student sometimes attended the lecture.

- Original: The company hired engineers.
  Transformed: The company hired several engineers.

- Original: The doctor examined the patients.
  Transformed: The doctor examined only one patient.

- Original: The store sold items quickly.
  Transformed: The store usually sold items quickly.
""",
    "Semantic Role Reversal":
    """# Transformation Type: Semantic Role Reversal
Definition: Swap Agent and Patient roles, fundamentally changing meaning; truth conditions not preserved.
Constraint/Rules:
- Reverse core roles.
- Keep sentence interpretable and plausible.
- Original truth conditions are not preserved.
- Maintain grammaticality and coherence.
- Events remain plausible.
Directionality: Not Preserved
Examples:
- Original: The doctor treated the patient with care and attention.
  Transformed: The patient treated the doctor with care and attention.
- Original: The car hit the tree during the storm and caused damage.
  Transformed: The tree hit the car during the storm.
- Original: The teacher questioned the student about the test answers.
  Transformed: The student questioned the teacher about the test answers.
- Original: The lawyer defended the client successfully in court.
  Transformed: The client defended the lawyer successfully in court.
- Original: The chef prepared the meal and served it to the guests.
  Transformed: The guests prepared the meal and served it to the chef.
""",
    "Antonym Substitution (Syntactically Similar)":
    """# Transformation Type: Antonym Substitution (Syntactically Similar)
Definition: Replace key terms with antonyms while keeping sentence structure mostly intact; meaning flipped.
Constraint/Rules:
- Reverse meaning with minimal structure changes.
- Sentence structure remains largely the same.
- Avoid syntactic paraphrase.
Directionality: Not Preserved
Examples:
- Original: The movie was fantastic and thrilling throughout.
  Transformed: The movie was terrible and boring throughout.
- Original: He is a generous and kind person.
  Transformed: He is a selfish and cruel person.
- Original: The weather today is pleasant and warm.
  Transformed: The weather today is unpleasant and cold.
- Original: The project was completed successfully and on time.
  Transformed: The project was completed unsuccessfully and late.
- Original: The speaker delivered an inspiring and motivating presentation.
  Transformed: The speaker delivered a dull and demotivating presentation.
""",
    "Antonym Substitution (Syntactically Dissimilar)":
    """# Transformation Type: Antonym Substitution (Syntactically Dissimilar)
Definition: Replace key terms with antonyms and restructure clauses or paraphrase freely; meaning flipped.
- Constraint/Rules:
- Reverse meaning with at least one structural change.
- At least one structural change (clause reordering, nominalization, etc.).
- Text must remain coherent.
Directionality: Not Preserved
Examples:
- Original: The committee approved the proposal after lengthy debate among members.
  Transformed: After extensive deliberation, the committee rejected the proposal.
- Original: The children enjoyed playing in the sunny park all afternoon.
  Transformed: The children found the sunny park utterly unenjoyable throughout the afternoon.
- Original: The student performed well in the exam and received high marks.
  Transformed: The student failed the exam and obtained low marks.
- Original: The manager handled the client’s complaint professionally and efficiently.
  Transformed: The manager botched the client’s complaint in an unprofessional manner.
- Original: The company produced high-quality and reliable products for customers.
  Transformed: The company produced shoddy and unreliable products for customers.
"""
}

    def _postprocess_response(self, response: str) -> str:
        # Extract the transformed text from the response
        match = re.search(r'Transformed:\s*(.*)', response, re.IGNORECASE)
        if match:
            cleaned_response = match.group(1).strip()
            cleaned_response = re.sub(r'^\s*["\']|["\']\s*$', '', cleaned_response)
            cleaned_response = re.sub(r'\s+', ' ', cleaned_response)
            cleaned_response = cleaned_response.replace('\n', ' ').replace('\t', ' ')
            return cleaned_response
        return None

    def _quick_validation(self, original: str, transformed: Optional[str]) -> tuple[bool, str]:
        if transformed is None:
            return False, "Empty transformed output."

        normalized_original = re.sub(r"\s+", " ", original.strip())
        normalized_transformed = re.sub(r"\s+", " ", transformed.strip())

        if not normalized_transformed:
            return False, "Transformed output is blank."
        if normalized_original == normalized_transformed:
            return False, "Output is identical to original."
        return True, "ok"

    def _parse_judge_response(self, response: str) -> tuple[bool, str, List[str]]:
        default_reason = "Judge returned invalid format."
        if not response:
            return False, default_reason, ["invalid_judge_format"]

        try:
            payload = json.loads(response)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response, flags=re.DOTALL)
            if not match:
                return False, default_reason, ["invalid_judge_format"]
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                return False, default_reason, ["invalid_judge_format"]

        valid = bool(payload.get("valid", False))
        reason = str(payload.get("reason", "No reason provided by judge."))
        violations = payload.get("violations", [])
        if not isinstance(violations, list):
            violations = [str(violations)]
        violations = [str(v) for v in violations]
        return valid, reason, violations

    def _judge_transformation(self, original: str, transformed: str, transformation_type: str) -> tuple[bool, str, List[str]]:
        judge_user_prompt = (
            "Evaluate this transformed sentence.\n"
            "Transformation Type:\n"
            f"{transformation_type}\n\n"
            "Transformation Type Specification:\n"
            f"{self.transformation_types[transformation_type]}\n\n"
            "Original Text:\n"
            f"{original}\n\n"
            "Transformed Text:\n"
            f"{transformed}\n\n"
            "Validation requirements:\n"
            "- Check type compliance and directionality compliance.\n"
            "- Check named entity integrity and relation integrity when required.\n"
            "- Check grammaticality and semantic plausibility.\n"
            "Return JSON only: {\"valid\": bool, \"reason\": string, \"violations\": [string]}"
        )

        judge_response = self.judge_llm_generator.generate(
            system_prompt=self.judge_system_prompt,
            user_prompt=judge_user_prompt,
            temperature=0.0,
        )
        return self._parse_judge_response(judge_response)

    def _build_regeneration_feedback(self, reason: str, violations: List[str]) -> str:
        violation_text = ", ".join(violations) if violations else "unspecified_violation"
        return (
            "\n# Previous output failed validation\n"
            f"Reason: {reason}\n"
            f"Violations: {violation_text}\n"
            "Regenerate a new transformed sentence that fixes these issues while preserving required entities and relations.\n"
            "Return only the required format."
        )

    def predict(self, text: str, transformation_type: Literal[TransformationLiteral]) -> str:
        base_user_prompt = (
            "Given the Original Text and Transformation Type, generate one transformed sentence that strictly follows the transformation rules and directionality.\n"
            "# Transformation Type Specification::\n"
            f"{self.transformation_types[transformation_type]}\n\n"
            "# Original Text:\n"
            f"{text}\n\n"
            "# Important:"
            "- Respect all global hard constraints."
            "- If your first attempt violates any constraint, silently regenerate before returning."
            "- Return only:"
            "Reasoning: <brief explanation of the transformation, what changes had been made, how it maintain similar>\n"
            "Transformed: <single transformed sentence>"
        )

        regeneration_feedback = ""
        last_candidate = None

        for _ in range(self.max_regeneration_attempts):
            user_prompt = f"{base_user_prompt}{regeneration_feedback}"
            response = self.llm_generator.generate(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
            )
            candidate = self._postprocess_response(response)
            last_candidate = candidate

            quick_ok, quick_reason = self._quick_validation(text, candidate)
            if not quick_ok:
                regeneration_feedback = self._build_regeneration_feedback(
                    quick_reason,
                    ["quick_validation_failed"],
                )
                continue

            is_valid, judge_reason, violations = self._judge_transformation(
                original=text,
                transformed=candidate,
                transformation_type=transformation_type,
            )
            if is_valid:
                return candidate

            regeneration_feedback = self._build_regeneration_feedback(judge_reason, violations)

        return last_candidate
    
    def predict_batch(
        self, 
        texts: List[str], 
        transformation_types: Union[TransformationLiteral, List[TransformationLiteral]],
        max_workers: Optional[int] = 10
    ) -> List[Optional[str]]:
        """
        Executes predictions in parallel with a progress bar and error handling.
        """
        # 1. Normalize transformation_types
        if isinstance(transformation_types, str):
            types_list = [transformation_types] * len(texts)
        else:
            if len(texts) != len(transformation_types):
                raise ValueError("Length of texts and transformation_types must match.")
            types_list = transformation_types

        results = [None] * len(texts)

        # 2. Parallel execution with Progress Bar
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Map futures to their original index
            future_to_index = {
                executor.submit(self.predict, text, t_type): i 
                for i, (text, t_type) in enumerate(zip(texts, types_list))
            }

            # Wrap as_completed with tqdm
            with tqdm(total=len(texts), desc="Predicting Transformations") as pbar:
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    try:
                        results[index] = future.result()
                    except Exception:
                        results[index] = None
                    
                    pbar.update(1)  # Increment progress bar

        return results
        
# from dotenv import load_dotenv
# load_dotenv()
# import os  
# if __name__ == "__main__":
#     llm_generator = LLMGenerator(
#         api_url=os.getenv("URL_LLM"),
#         model_name=os.getenv("MODEL_NAME"),
#         api_key=os.getenv("API_KEY")
#     )
#     meaning_preservation_transformation = MeaningPreservationTransformation(llm_generator)
#     text = "The scientist conducted the experiment with precision and documented all results."
#     transformation_types = [
#         "Active-Passive Voice",
#         "Double Negation & Negation-Antonym",
#         "Synonym Substitution (Syntactically Similar)",
#         "Synonym Substitution (Syntactically Dissimilar)",
#         "Honorific & Formality Shift",
#         "Syntactic Restructuring",
#         "Hypernymy & Generalization",
#         "Quantifiers & Scope Change",
#         "Semantic Role Reversal",
#         "Antonym Substitution (Syntactically Similar)",
#         "Antonym Substitution (Syntactically Dissimilar)"
#     ]
#     print(f"Original Text: {text}\n")
#     results = meaning_preservation_transformation.predict_batch([text]*len(transformation_types), transformation_types, max_workers=24)
#     for transformation_type, result in zip(transformation_types, results):
#         print(f"Transformation Type: {transformation_type}\nTransformed Text: {result}\n")
    