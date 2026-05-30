import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))
import pandas as pd
from src.meaning_perservation_analysys.pretrained import (
    BERTScoreScorer, 
    BLEURTScorer, 
    BLEUScorer, 
    METEORScorer, 
    ROUGEScorer, 
    CHRFScorer,
    MeaningPreservationTransformer
)
from src.meaning_perservation_analysys.llm import MeaningPerservationLLM
from src.utils.llm import LLMGeneratorLogprobs as LLMGenerator
import argparse
from typing import Literal
import os 
from tqdm import tqdm

def main(args):
    # Load the input data
    data = pd.read_csv(args.input_file)
    filename = f"meaning_preservation_predictions_{args.model_type}_{args.model_name_or_path.replace('/', '_')}.csv"
    output_path = os.path.join(args.output_file, filename)
    # Check 
    # data = data.sample(n=2, random_state=42)

    # check that sentences columns are present and the label too
    if "sentence1" not in data.columns or "sentence2" not in data.columns or "label" not in data.columns:
        raise ValueError("Input file must contain 'sentence1', 'sentence2', and 'label' columns.")

    # Resume from an existing output file when it matches the current input.
    if os.path.exists(output_path):
        cached_data = pd.read_csv(output_path)
        cache_is_compatible = (
            len(cached_data) == len(data)
            and all(col in cached_data.columns for col in ["sentence1", "sentence2", "label", "prediction"])
            and cached_data[["sentence1", "sentence2", "label"]].equals(data[["sentence1", "sentence2", "label"]])
        )
        if cache_is_compatible:
            data["prediction"] = cached_data["prediction"]
            print(f"Resuming from cache: {output_path}")
        else:
            print(f"Ignoring incompatible cache file: {output_path}")

    if "prediction" not in data.columns:
        data["prediction"] = pd.NA

    model_type = args.model_type
    if model_type == "bert_score":
        scorer = BERTScoreScorer()
    elif model_type == "bleurt":
        scorer = BLEURTScorer()
    elif model_type == "bleu":
        scorer = BLEUScorer()
    elif model_type == "meteor":
        scorer = METEORScorer()
    elif model_type == "rouge":
        scorer = ROUGEScorer()
    elif model_type == "chrf":
        scorer = CHRFScorer()
    elif model_type == "transformer":
        scorer = MeaningPreservationTransformer(model_name=args.model_name_or_path)
    elif model_type == "llm":
        llm = LLMGenerator(api_key=args.api_key, api_url=args.api_url, model_name=args.model_name_or_path)
        scorer = MeaningPerservationLLM(llm_generator=llm)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    # Generate predictions
    batch_size = args.batch_size
    prediction_batch_size = batch_size * 4  # Process 4 batches at a time to speed up predictions
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    for i in tqdm(range(0, len(data), prediction_batch_size), desc="Generating Predictions"):
        batch_indices = data.index[i:i+prediction_batch_size]
        missing_mask = data.loc[batch_indices, "prediction"].isna()
        if not missing_mask.any():
            continue

        rows_to_predict = data.loc[batch_indices].loc[missing_mask]
        sentences1 = rows_to_predict["sentence1"].tolist()
        sentences2 = rows_to_predict["sentence2"].tolist()
        if model_type == "llm":
            predictions = scorer.predict_batch(sentences1, sentences2, type=args.prediction_llm_type, batch_size=batch_size)
        else:
            predictions = scorer.predict_batch(sentences1, sentences2, batch_size=batch_size)
        data.loc[rows_to_predict.index, "prediction"] = predictions

        # Persist progress after each batch so runs can resume safely.
        data.to_csv(output_path, index=False)
    
    # Save the output data
    data.to_csv(output_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate meaining preservation predictions using various metrics and LLMs.")
    parser.add_argument("--input_file", type=str, default="data/raw/meaning_preservation_datasets.csv",  help="The input file containing the data for predictions.")
    parser.add_argument("--output_file", type=str, default="data/base_pred/meaning_preservation/",  help="The output file to save the predictions.")
    parser.add_argument("--model_type", type= str, choices=["bert_score", "bleurt", "bleu", "meteor", "rouge", "chrf", "transformer", "llm"], default="bleu",  help="The type of model to use for predictions.")
    parser.add_argument("--model_name_or_path", type=str, default=os.getenv("MODEL_NAME"), help="The name or path of the model to use for predictions.")
    parser.add_argument("--batch_size", type=int, default=4, help="The batch size to use for predictions.")
    parser.add_argument("--api_key", type=str, default=os.getenv("API_KEY"), help="The API key to use for LLM predictions.")
    parser.add_argument("--api_url", type=str, default=os.getenv("URL_LLM"), help="The API URL to use for LLM predictions.")
    parser.add_argument("--prediction_llm_type", type=str, choices=["zero-shot", "few-shot"], default="zero-shot", help="The type of LLM prediction to use (zero-shot or few-shot).")
    args = parser.parse_args()
    
    if args.model_type == "transformer" and not args.model_name_or_path:
        raise ValueError("Model name or path must be provided for transformer model type.")
    if args.model_type == "llm" and (not args.api_key or not args.api_url or not args.model_name_or_path):
        raise ValueError("API key, URL, and model name or path must be provided for LLM model type.")
    
    main(args)