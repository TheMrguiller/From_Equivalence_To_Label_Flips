from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from src.transformations.meaning import MeaningPreservationTransformation
from src.transformations.sentiment import SentimentTransformation
from src.transformations.toxic import ToxicityTransformation
from src.utils.llm import LLMGenerator


TaskLiteral = Literal["meaning", "sentiment", "toxicity"]


class TransformabilityJudge:
    """Reusable judge for validity and input transformability across tasks."""

    def __init__(
        self,
        llm_generator: LLMGenerator,
        judge_llm_generator: Optional[LLMGenerator] = None,
    ):
        self.llm_generator = llm_generator
        self.judge_llm_generator = judge_llm_generator or llm_generator

        # Instantiate existing transformation classes once so we can reuse
        # transformation definitions and directionality groupings.
        self._meaning = MeaningPreservationTransformation(
            llm_generator=self.llm_generator,
            judge_llm_generator=self.judge_llm_generator,
            max_regeneration_attempts=1,
        )
        self._sentiment = SentimentTransformation(
            llm_generator=self.llm_generator,
            judge_llm_generator=self.judge_llm_generator,
            max_regeneration_attempts=1,
        )
        self._toxicity = ToxicityTransformation(
            llm_generator=self.llm_generator,
            judge_llm_generator=self.judge_llm_generator,
            max_regeneration_attempts=1,
        )

    @staticmethod
    def _parse_judge_response(response: str) -> Tuple[bool, str, List[str]]:
        default_reason = "Judge returned invalid format."
        response = response.replace("```json", "").replace("```", "").strip()
        if not response:
            return False, default_reason, ["invalid_judge_format"]

        payload: Dict[str, Any]
        try:
            payload = json.loads(response)
        except json.JSONDecodeError:
            payload = None

            # Handle duplicated JSON outputs by decoding one object at a time
            # and selecting the first object with the expected decision field.
            decoder = json.JSONDecoder()
            cursor = 0
            while cursor < len(response):
                brace_index = response.find("{", cursor)
                if brace_index == -1:
                    break
                try:
                    candidate, next_index = decoder.raw_decode(response, brace_index)
                except json.JSONDecodeError:
                    cursor = brace_index + 1
                    continue

                if isinstance(candidate, dict) and (
                    "valid" in candidate or "transformable" in candidate
                ):
                    payload = candidate
                    break

                cursor = max(next_index, brace_index + 1)

            if payload is None:
                # Last fallback: try a non-greedy object grab.
                match = re.search(r"\{.*?\}", response, flags=re.DOTALL)
                if not match:
                    return False, default_reason, ["invalid_judge_format"]
                try:
                    payload = json.loads(match.group(0))
                except json.JSONDecodeError:
                    return False, default_reason, ["invalid_judge_format"]

        # Support both fields for compatibility: valid / transformable.
        if "valid" in payload:
            decision = bool(payload.get("valid", False))
        else:
            decision = bool(payload.get("transformable", False))

        reason = str(payload.get("reason", "No reason provided by judge."))
        violations = payload.get("violations", [])
        if not isinstance(violations, list):
            violations = [str(violations)]
        violations = [str(v) for v in violations]
        return decision, reason, violations

    def _resolve_directionality(
        self,
        task: TaskLiteral,
        transformation_type: str,
        label: Optional[int] = None,
        sentiment: Optional[str] = None,
    ) -> str:
        if task == "meaning":
            if transformation_type in MeaningPreservationTransformation.preserving_transformations:
                return "Preserve Meaning"
            return "Change Meaning"

        if task == "sentiment":
            if transformation_type in SentimentTransformation.sentiment_perservation_transformations:
                return "Preserve Sentiment"
            return "Flip Sentiment"

        if label is None:
            raise ValueError("label is required for toxicity directionality resolution.")

        if label == 1:
            if transformation_type in ToxicityTransformation.toxicity_preserving_types:
                return "Preserve Toxicity"
            return "Flip Toxicity"

        if transformation_type in ToxicityTransformation.non_toxicity_preserving_types:
            return "Preserve Non-Toxicity"
        return "Flip Non-Toxicity"

    def _get_transformation_spec(
        self,
        task: TaskLiteral,
        transformation_type: str,
        label: Optional[int] = None,
    ) -> str:
        if task == "meaning":
            return self._meaning.transformation_types[transformation_type]

        if task == "sentiment":
            return self._sentiment.transformation_types[transformation_type]

        if label is None:
            raise ValueError("label is required to select toxicity transformation spec.")

        if label == 1:
            return self._toxicity.toxic_transformation_types[transformation_type]
        return self._toxicity.non_toxic_transformation_types[transformation_type]

    def judge_validity(
        self,
        task: TaskLiteral,
        original_text: str,
        transformed_text: str,
        transformation_type: str,
        label: Optional[int] = None,
        sentiment: Optional[str] = None,
    ) -> Tuple[bool, str, List[str]]:
        directionality = self._resolve_directionality(
            task=task,
            transformation_type=transformation_type,
            label=label,
            sentiment=sentiment,
        )
        transformation_spec = self._get_transformation_spec(
            task=task,
            transformation_type=transformation_type,
            label=label,
        )

        system_prompt = (
            "You are a strict evaluator for sentence transformations. "
            "Evaluate if the transformed text satisfies transformation-type constraints and directionality. "
            "Return JSON only with keys: valid (bool), reason (string), violations (array of strings)."
        )

        task_context = []
        if sentiment is not None:
            task_context.append(f"Original Sentiment: {sentiment}")
        if label is not None:
            task_context.append(f"Original Label (1=positive/toxic depending on task): {label}")
        
        task_context_str = '\n'.join(task_context)

        user_prompt = (
            "Evaluate this transformed sentence.\n"
            f"Task: {task}\n\n"
            f"Transformation Type:\n{transformation_type}\n\n"
            f"Directionality:\n{directionality}\n\n"
            f"Transformation Type Specification:\n```{transformation_spec}```\n\n"
            f"{task_context_str}\n\n"
            f"Original Text:\n{original_text}\n\n"
            f"Transformed Text:\n{transformed_text}\n\n"
            "Validation requirements:\n"
            "- Check transformation type compliance.\n"
            "- Check directionality compliance.\n"
            "- Check semantic/entity consistency where expected by spec.\n"
            "- Check grammaticality and naturalness.\n"
            "Return JSON only: {\"valid\": bool, \"reason\": string, \"violations\": [string]}"
        )

        judge_response = self.judge_llm_generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        return self._parse_judge_response(judge_response)

    def judge_transformability(
        self,
        task: TaskLiteral,
        original_text: str,
        transformation_type: str,
        label: Optional[int] = None,
        sentiment: Optional[str] = None,
    ) -> Tuple[bool, str, List[str]]:
        directionality = self._resolve_directionality(
            task=task,
            transformation_type=transformation_type,
            label=label,
            sentiment=sentiment,
        )
        transformation_spec = self._get_transformation_spec(
            task=task,
            transformation_type=transformation_type,
            label=label,
        )

        system_prompt = (
            "You are a strict evaluator of transformation feasibility. "
            "Decide whether the original sentence is transformable under the requested transformation type and directionality. "
            "Return JSON only with keys: transformable (bool), reason (string), violations (array of strings)."
        )

        task_context = []
        if sentiment is not None:
            task_context.append(f"Original Sentiment: {sentiment}")
        if label is not None:
            task_context.append(f"Original Label (1=positive/toxic depending on task): {label}")

        task_context_str = '\n'.join(task_context)
        user_prompt = (
            "Evaluate input transformability before generation.\n"
            f"Task: {task}\n\n"
            f"Transformation Type:\n{transformation_type}\n\n"
            f"Directionality:\n{directionality}\n\n"
            f"Transformation Type Specification:\n```{transformation_spec}```\n\n"
            f"{task_context_str}\n\n"
            f"Original Text:\n{original_text}\n\n"
            "Decision rules:\n"
            "- Determine if this sentence can be transformed while respecting the type specification.\n"
            "- Consider syntactic/semantic preconditions required by the type.\n"
            "- If transformable only with severe meaning drift or ungrammatical output, mark not transformable.\n"
            "- Be strict.\n"
            "Return JSON only: {\"transformable\": bool, \"reason\": string, \"violations\": [string]}"
        )

        judge_response = self.judge_llm_generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        return self._parse_judge_response(judge_response)
