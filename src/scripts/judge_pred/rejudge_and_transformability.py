import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))

import argparse
import ast
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from src.transformations.transformability import TransformabilityJudge
from src.utils.llm import LLMGenerator


def _safe_literal_eval(value: Any, default: Any):
    if pd.isna(value):
        return default
    if isinstance(value, (list, dict)):
        return value
    text = str(value).strip()
    if not text:
        return default
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return default


def _normalize_sentiment(label: Any, explicit_sentiment: Optional[Any] = None) -> Optional[str]:
    if explicit_sentiment is not None and not pd.isna(explicit_sentiment):
        return str(explicit_sentiment)

    if isinstance(label, str):
        low = label.strip().lower()
        if low in {"positive", "negative", "neutral"}:
            return low.capitalize()

    if isinstance(label, (int, float)) and not pd.isna(label):
        # Fallback convention for binary sentiment labels.
        return "Positive" if int(label) == 1 else "Negative"

    return None


def _rows_for_sentiment(df: pd.DataFrame) -> List[Dict[str, Any]]:
    required = {"sentence", "label", "sentence_transformations"}
    if not required.issubset(df.columns):
        raise ValueError(f"Input file for sentiment must contain columns: {sorted(required)}")

    rows: List[Dict[str, Any]] = []
    for _, record in df.iterrows():
        transformations = _safe_literal_eval(record["sentence_transformations"], [])
        sentiment = _normalize_sentiment(record["label"], record.get("sentiment"))
        for item in transformations:
            rows.append(
                {
                    "task": "sentiment",
                    "original_text": str(record["sentence"]),
                    "transformed_text": str(item.get("transformed_sentence", "")),
                    "transformation_type": str(item.get("transformation_type", "")),
                    "label": record["label"],
                    "sentiment": sentiment,
                }
            )
    return rows


def _rows_for_toxicity(df: pd.DataFrame) -> List[Dict[str, Any]]:
    required = {"sentence", "label", "sentence_transformations"}
    if not required.issubset(df.columns):
        raise ValueError(f"Input file for toxicity must contain columns: {sorted(required)}")

    rows: List[Dict[str, Any]] = []
    for _, record in df.iterrows():
        transformations = _safe_literal_eval(record["sentence_transformations"], [])
        label = int(record["label"])
        for item in transformations:
            rows.append(
                {
                    "task": "toxicity",
                    "original_text": str(record["sentence"]),
                    "transformed_text": str(item.get("transformed_sentence", "")),
                    "transformation_type": str(item.get("transformation_type", "")),
                    "label": label,
                    "sentiment": None,
                }
            )
    return rows


def _rows_for_meaning(df: pd.DataFrame) -> List[Dict[str, Any]]:
    required = {"sentence1", "sentence2", "label", "sentence1_transformations", "sentence2_transformations"}
    if not required.issubset(df.columns):
        raise ValueError(f"Input file for meaning must contain columns: {sorted(required)}")

    rows: List[Dict[str, Any]] = []
    for _, record in df.iterrows():
        t1 = _safe_literal_eval(record["sentence1_transformations"], [])
        t2 = _safe_literal_eval(record["sentence2_transformations"], [])

        for item in t1:
            rows.append(
                {
                    "task": "meaning",
                    "original_text": str(record["sentence1"]),
                    "transformed_text": str(item.get("transformed_sentence", "")),
                    "transformation_type": str(item.get("transformation_type", "")),
                    "label": record["label"],
                    "sentiment": None,
                    "anchor_sentence": "sentence1",
                    "paired_sentence": str(record["sentence2"]),
                }
            )

        for item in t2:
            rows.append(
                {
                    "task": "meaning",
                    "original_text": str(record["sentence2"]),
                    "transformed_text": str(item.get("transformed_sentence", "")),
                    "transformation_type": str(item.get("transformation_type", "")),
                    "label": record["label"],
                    "sentiment": None,
                    "anchor_sentence": "sentence2",
                    "paired_sentence": str(record["sentence1"]),
                }
            )
    return rows


def _flatten_input(task: str, df: pd.DataFrame) -> List[Dict[str, Any]]:
    if task == "sentiment":
        return _rows_for_sentiment(df)
    if task == "toxicity":
        return _rows_for_toxicity(df)
    if task == "meaning":
        return _rows_for_meaning(df)
    raise ValueError(f"Unsupported task: {task}")


def _ensure_parent_dir(file_path: str):
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _evaluate_row(
    judge: TransformabilityJudge,
    task: str,
    row: Dict[str, Any],
) -> Dict[str, Any]:
    original_text = row["original_text"]
    transformed_text = row["transformed_text"]
    transformation_type = row["transformation_type"]
    label = row.get("label")
    sentiment = row.get("sentiment")

    valid, valid_reason, valid_violations = judge.judge_validity(
        task=task,
        original_text=original_text,
        transformed_text=transformed_text,
        transformation_type=transformation_type,
        label=int(label) if task == "toxicity" else None,
        sentiment=sentiment,
    )

    transformable, trans_reason, trans_violations = judge.judge_transformability(
        task=task,
        original_text=original_text,
        transformation_type=transformation_type,
        label=int(label) if task == "toxicity" else None,
        sentiment=sentiment,
    )

    output_row = dict(row)
    output_row.update(
        {
            "judge_valid": valid,
            "judge_reason": valid_reason,
            "judge_violations": json.dumps(valid_violations, ensure_ascii=True),
            "transformable": transformable,
            "transformability_reason": trans_reason,
            "transformability_violations": json.dumps(trans_violations, ensure_ascii=True),
        }
    )
    return output_row


def main(args):
    df = pd.read_csv(args.input_file)
    rows = _flatten_input(args.task, df)

    llm = LLMGenerator(
        api_key=args.api_key,
        api_url=args.api_url,
        model_name=args.model_name_or_path,
    )
    judge = TransformabilityJudge(llm_generator=llm)

    _ensure_parent_dir(args.output_file)
    cache_path = args.output_file.replace(".csv", "_cache.csv")
    checkpoint_path = args.output_file.replace(".csv", "_checkpoint.json")

    start_index = 0
    if os.path.exists(cache_path) and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            start_index = int(json.load(f).get("last_index", 0))
        start_index = max(0, min(start_index, len(rows)))
        print(f"Resuming from index {start_index}")

    buffer: List[Dict[str, Any]] = []

    if start_index < len(rows):
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            with tqdm(total=len(rows) - start_index, desc="Rejudge + Transformability") as pbar:
                batch_start = start_index
                while batch_start < len(rows):
                    batch_end = min(batch_start + args.submit_batch_size, len(rows))
                    index_row_pairs = [(idx, rows[idx]) for idx in range(batch_start, batch_end)]

                    future_to_index = {
                        executor.submit(_evaluate_row, judge, args.task, row): idx
                        for idx, row in index_row_pairs
                    }

                    completed_rows: Dict[int, Dict[str, Any]] = {}
                    for future in as_completed(future_to_index):
                        idx = future_to_index[future]
                        try:
                            completed_rows[idx] = future.result()
                        except Exception as exc:
                            failed_row = dict(rows[idx])
                            failed_row.update(
                                {
                                    "judge_valid": False,
                                    "judge_reason": f"worker_exception: {type(exc).__name__}",
                                    "judge_violations": json.dumps([str(exc)], ensure_ascii=True),
                                    "transformable": False,
                                    "transformability_reason": f"worker_exception: {type(exc).__name__}",
                                    "transformability_violations": json.dumps([str(exc)], ensure_ascii=True),
                                }
                            )
                            completed_rows[idx] = failed_row
                        pbar.update(1)

                    # Preserve dataset order even though execution is parallel.
                    for idx in range(batch_start, batch_end):
                        buffer.append(completed_rows[idx])

                    if len(buffer) >= args.flush_every:
                        batch_df = pd.DataFrame(buffer)
                        write_header = (not os.path.exists(cache_path)) or os.path.getsize(cache_path) == 0
                        batch_df.to_csv(cache_path, mode="a", header=write_header, index=False)
                        buffer.clear()

                    with open(checkpoint_path, "w", encoding="utf-8") as f:
                        json.dump({"last_index": batch_end}, f)

                    batch_start = batch_end

    if buffer:
        batch_df = pd.DataFrame(buffer)
        write_header = (not os.path.exists(cache_path)) or os.path.getsize(cache_path) == 0
        batch_df.to_csv(cache_path, mode="a", header=write_header, index=False)

    if os.path.exists(cache_path):
        os.replace(cache_path, args.output_file)

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"Saved results to {args.output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run transformed-text validity rejudge and original-text transformability assessment."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="toxicity",
        choices=["meaning", "sentiment", "toxicity"],
        help="Task domain to evaluate.",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/processed/toxicity_detection_datasets.csv",
        help="Input dataset with transformation outputs.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="data/judge_transformability/toxicity_detection_datasets_judged.csv",
        help="Output CSV with rejudge and transformability columns.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=os.getenv("MODEL_NAME"),
        help="Judge model name.",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.getenv("API_KEY"),
        help="API key for judge model.",
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default=os.getenv("URL_LLM"),
        help="API URL for judge model.",
    )
    parser.add_argument(
        "--flush_every",
        type=int,
        default=2,
        help="Rows to accumulate before appending to cache CSV.",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=12,
        help="Number of worker threads for parallel judge calls.",
    )
    parser.add_argument(
        "--submit_batch_size",
        type=int,
        default=12,
        help="How many rows to submit in parallel per scheduling batch.",
    )

    args = parser.parse_args()

    if not args.model_name_or_path:
        raise ValueError("model_name_or_path must be provided.")
    if not args.api_key:
        raise ValueError("api_key must be provided.")
    if args.max_workers < 1:
        raise ValueError("max_workers must be >= 1.")
    if args.submit_batch_size < 1:
        raise ValueError("submit_batch_size must be >= 1.")
    if args.flush_every < 1:
        raise ValueError("flush_every must be >= 1.")

    main(args)
