import sys
import pathlib

from tqdm import tqdm
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))
import pandas as pd
from src.toxicity_analysis.pretrained import (
    ToxicityMetricDetoxify,
    ToxicityMetricTransformers
)
from src.toxicity_analysis.llm import ToxicityAnalysisLLM
from src.utils.llm import LLMGenerator
import argparse
from typing import Literal
import os 


def main(args):
    # Load the input data
    data = pd.read_csv(args.input_file)
    output_path = args.output_file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model_type = args.model_type
    model_name = args.model_name_or_path if args.model_name_or_path else "default"
    model_name = model_name.replace("/", "_")  # Sanitize model name for file paths
    output_path = os.path.join(output_path, f"toxicity_predictions_{model_type}_{model_name}.csv")
    # data = pd.concat([data.iloc[:2], data.iloc[-2:]]) # Sample 20 rows for testing
    # data.reset_index(drop=True, inplace=True)
    # check that sentences columns are present and the label too
    if "sentence" not in data.columns or "label" not in data.columns:
        raise ValueError("Input file must contain 'sentence' and 'label' columns.")

    # Resume from an existing output file when it matches the current input.
    if os.path.exists(output_path):
        cached_data = pd.read_csv(output_path)
        cache_is_compatible = (
            len(cached_data) == len(data)
            and all(col in cached_data.columns for col in ["sentence", "label", "prediction"])
            and cached_data[["sentence", "label"]].equals(data[["sentence", "label"]])
        )
        if cache_is_compatible:
            data["prediction"] = cached_data["prediction"]
            print(f"Resuming from cache: {output_path}")
        else:
            print(f"Ignoring incompatible cache file: {output_path}")

    if "prediction" not in data.columns:
        data["prediction"] = pd.NA

    model_type = args.model_type
    if model_type == "detoxify":
        scorer = ToxicityMetricDetoxify(model_name=args.model_name_or_path)
    elif model_type == "transformer":
        scorer = ToxicityMetricTransformers(model_name=args.model_name_or_path)
    elif model_type == "llm":
        llm = LLMGenerator(api_key=args.api_key, api_url=args.api_url, model_name=args.model_name_or_path)
        scorer = ToxicityAnalysisLLM(llm_generator=llm)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    # Generate predictions
    batch_size = args.batch_size
    prediction_batch_size = batch_size * 4  # Process 4 batches at a time to speed up predictions
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    for i in tqdm(range(0, len(data), prediction_batch_size)):
        batch_indices = data.index[i:i+prediction_batch_size]
        missing_mask = data.loc[batch_indices, "prediction"].isna()
        if not missing_mask.any():
            continue

        rows_to_predict = data.loc[batch_indices].loc[missing_mask]
        sentences = rows_to_predict["sentence"].tolist()
        if model_type == "llm":
            predictions = scorer.predict_batch(sentences, type=args.prediction_llm_type, batch_size=batch_size)
        else:
            predictions = scorer.predict_batch(sentences, batch_size=batch_size)
        data.loc[rows_to_predict.index, "prediction"] = predictions

        # Persist progress after each batch so runs can resume safely.
        data.to_csv(output_path, index=False)
    
    # Save the output data
    data.to_csv(output_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate toxicity predictions using various metrics and LLMs.")
    parser.add_argument("--input_file", type=str, default="data/raw/toxicity_detection_datasets.csv",  help="The input file containing the data for predictions.")
    parser.add_argument("--output_file", type=str, default="data/base_pred/toxicity/",  help="The output file to save the predictions.")
    parser.add_argument("--model_type", type= str, choices=["detoxify","transformer", "llm"], default="llm",  help="The type of model to use for predictions.")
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