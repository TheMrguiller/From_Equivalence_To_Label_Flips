import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))
import pandas as pd
from tqdm import tqdm
from src.transformations.sentiment import SentimentTransformation
from src.utils.llm import LLMGenerator
import os
import argparse
import json
from dotenv import load_dotenv
load_dotenv()


def _parse_cache_content(cache_content: str, cache_file: str) -> list:
    if not cache_content:
        return []

    if cache_content[0] == "[":
        # Could be a legacy single JSON array, or JSONL where each line is a list.
        try:
            return json.loads(cache_content)
        except json.JSONDecodeError:
            pass

    transformed_data = []
    skipped_lines = 0
    for line_no, line in enumerate(cache_content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            transformed_data.append(json.loads(line))
        except json.JSONDecodeError:
            skipped_lines += 1
            print(f"Skipping invalid cache line {line_no} in {cache_file}.")

    if skipped_lines:
        print(f"Loaded cache with {skipped_lines} invalid lines skipped.")

    return transformed_data


def _write_jsonl_cache(cache_file: str, data: list) -> None:
    temp_cache_file = f"{cache_file}.tmp"
    with open(temp_cache_file, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(temp_cache_file, cache_file)

def perform_transformation(sentences: list[str],sentiments: list[str], transformation: SentimentTransformation, transformation_types: list[SentimentTransformation.TransformationLiteral], max_workers: int = 10, cache_file: str = None, batch_size: int = 50) -> list:
    transformed_data = []
    start_idx = 0

    if cache_file and cache_file.endswith(".jsonl") and not os.path.exists(cache_file):
        legacy_cache_file = cache_file.replace(".jsonl", ".json")
        if os.path.exists(legacy_cache_file):
            print(f"Found legacy cache file {legacy_cache_file}. Converting to {cache_file}.")
            try:
                with open(legacy_cache_file, "r", encoding="utf-8") as f:
                    legacy_content = f.read().strip()
                if legacy_content:
                    legacy_data = _parse_cache_content(legacy_content, legacy_cache_file)
                    _write_jsonl_cache(cache_file, legacy_data)
            except json.JSONDecodeError:
                print(f"Could not convert legacy cache {legacy_cache_file}. Ignoring it.")

    if cache_file and os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cache_content = f.read().strip()

            transformed_data = _parse_cache_content(cache_content, cache_file)

            start_idx = len(transformed_data)
            print(f"Loaded {start_idx} previously processed sentences from {cache_file}.")
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Could not read {cache_file} ({exc}). Starting from scratch.")

    num_types = len(transformation_types)
    sentences_to_process = sentences[start_idx:]
    
    if not sentences_to_process:
        print("All sentences have already been processed.")
        return transformed_data
    # Process in chunks
    for i in tqdm(range(0, len(sentences_to_process), batch_size), desc="Processing Batches"):
        batch_sentences = sentences_to_process[i:i + batch_size]
        batch_sentiments = sentiments[i:i + batch_size]
        
        flat_sentiments = []
        for sentiment in batch_sentiments:
            if sentiment == 0:
                flat_sentiments.extend(["Negative"] * num_types)
            elif sentiment == 1:
                flat_sentiments.extend(["Positive"] * num_types)
            else:
                flat_sentiments.extend(["Unknown"] * num_types)  # Handle unexpected sentiment values
        flat_sentences = []
        flat_types = []
        for sentence in batch_sentences:
            flat_sentences.extend([sentence] * num_types)
            flat_types.extend(transformation_types)

        print(f"\nPredicting transformations in a batch of {len(flat_sentences)} tasks...")
        flat_results = transformation.predict_batch(flat_sentences,flat_sentiments, flat_types, max_workers=max_workers)
        
        batch_transformed_data = []
        for j in range(len(batch_sentences)):
            sentence_transformed_data = []
            for k in range(num_types):
                idx = j * num_types + k
                sentence_transformed_data.append({
                    "transformation_type": flat_types[idx],
                    "transformed_sentence": flat_results[idx]
                })
            batch_transformed_data.append(sentence_transformed_data)
            
        transformed_data.extend(batch_transformed_data)

        # Update cache file after every batch
        if cache_file:
            with open(cache_file, "a", encoding="utf-8") as f:
                for item in batch_transformed_data:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
    # os.remove(cache_file)  # Remove cache file after processing is complete
    return transformed_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Sentiment Transformation")
    parser.add_argument("--input-file", default="data/raw/sentiment_analysis_datasets.csv", help="Path to the input CSV file")
    parser.add_argument("--output-file", default="data/processed/sentiment_analysis_datasets.csv", help="Path to the output CSV file")
    parser.add_argument("--api_url", default=os.getenv("URL_LLM"), help="URL of the LLM API")
    parser.add_argument("--model_name", default=os.getenv("MODEL_NAME"), help="Name of the LLM model to use")
    parser.add_argument("--api_key", default=os.getenv("API_KEY"), help="API key for authentication with the LLM API")
    parser.add_argument("--max-workers", type=int, default=10, help="Maximum number of worker threads for parallel processing")
    parser.add_argument("--batch_size", type=int, default=50, help="Number of sentences to process in each batch")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    # Load dataset
    df = pd.read_csv(args.input_file)
    llm_generator = LLMGenerator(
         api_url=args.api_url, 
         model_name=args.model_name, 
         api_key=args.api_key
     )
    transformation = SentimentTransformation(llm_generator)
    transformation_types = transformation.TransformationLiteral.__args__
    
    # df = pd.concat([df.iloc[:2], df.iloc[-2:]]) # Sample 20 rows for testing
    # df.reset_index(drop=True, inplace=True)
    # We need to perform the transformation for the sentence1 and sentence2 separately to ensure that we are transforming the same sentence with all transformation types
    sentences1 = df["sentence"].tolist()
    sentiments = df["label"].tolist()
    cache_file1 = args.output_file.replace(".csv", "_cache1.jsonl")
    transformed_sentences1 = perform_transformation(sentences1,sentiments, transformation, transformation_types, max_workers=args.max_workers, cache_file=cache_file1, batch_size=args.batch_size)
    df["sentence_transformations"] = transformed_sentences1
    df.to_csv(args.output_file, index=False)