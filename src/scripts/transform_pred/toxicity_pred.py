import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))
import pandas as pd
from src.toxicity_analysis.pretrained import (
    ToxicityMetricDetoxify,
    ToxicityMetricTransformers
)
from src.toxicity_analysis.llm import ToxicityAnalysisLLM
from src.transformations.toxic import ToxicityTransformation
from src.utils.llm import LLMGenerator
import argparse
from typing import Literal
import os 
from tqdm import tqdm

def main(args):
    # Load the input data
    data = pd.read_csv(args.input_file)
    # data["sentence_transformations"] = data["sentence_transformations"].apply(lambda x: eval(x) if pd.notnull(x) else [])
    toxicity_preserving_types = ToxicityTransformation.toxicity_preserving_types
    non_toxic_perserving_types = ToxicityTransformation.non_toxicity_preserving_types
    # check that sentences columns are present and the label too
    # if "sentence" not in data.columns or "label" not in data.columns or "sentence_transformations" not in data.columns:
    #     raise ValueError("Input file must contain 'sentence', 'label', and 'sentence_transformations' columns.")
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
        
    # Determine output paths
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    model_name = args.model_name_or_path.replace("/", "_") if args.model_name_or_path else "default_model"
    filename = f"toxicity_predictions_{model_type}_{model_name}.csv"
    output_path = os.path.join(os.path.dirname(args.output_file), filename)
    
    # Caching setup
    cache_path = output_path.replace('.csv', '_cache.csv')
    checkpoint_file = output_path.replace('.csv', '_checkpoint.json')
    import json
    
    if os.path.exists(cache_path) and os.path.exists(checkpoint_file):
        print(f"Loading cached data from {cache_path}")
        with open(checkpoint_file, 'r') as f:
            start_i = json.load(f).get('last_index', 0)
        print(f"Resuming from index {start_i}")
    else:
        start_i = 0
    data = data[(data["judge_valid"] == True) & (data["transformable"] == True)].reset_index(drop=True)

    
    if model_type == "llm":
        from transformers import AutoTokenizer
        print(f"Loading tokenizer for {args.tokenizer_model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model_name,trust_remote_code=True)
        except Exception as e:
            print(f"Failed to load tokenizer: {e}")
            return
        
        system_prompt = scorer.system_prompt
        if args.prediction_llm_type == "few-shot":
            system_prompt += "\n\n" + scorer.fewshot
        
        sys_tokens = len(tokenizer.encode(system_prompt))
        
        print(f"\n--- Prompt Length Check for entire dataset ---")
        print(f"Model: {args.tokenizer_model_name}")
        print(f"Type: {args.prediction_llm_type}")
        print(f"System prompt tokens: {sys_tokens}")
        
        max_tokens = 0
        exceeded_count = 0
        limit = int(8192/2)
        
        for idx, row in tqdm(data.iterrows(), total=len(data), desc="Checking lengths"):
            text = str(row["transformed_text"]) if pd.notnull(row["transformed_text"]) else ""
            user_prompt = f"Text: {text}"
            usr_tokens = len(tokenizer.encode(user_prompt))
            total_tokens = sys_tokens + usr_tokens
            if total_tokens > max_tokens:
                max_tokens = total_tokens
            if total_tokens > limit:
                exceeded_count += 1
                # Truncate the text to fit, ignoring special tokens so they don't get embedded in the text
                encoded_tokens = tokenizer.encode(text, truncation=True, max_length=limit - sys_tokens, add_special_tokens=False)
                truncated_text = tokenizer.decode(encoded_tokens, skip_special_tokens=True)
                data.at[idx, "transformed_text"] = truncated_text
        
        print(f"---------------------------")
        print(f"Max tokens found: {max_tokens}")
        print(f"Number of samples exceeding {limit} tokens: {exceeded_count}")
        print(f"---------------------------\n")
        print("Exiting because --check_prompt_length_only was passed.")
    else:
        print("Model type is not llm, --check_prompt_length_only applies only to llms.")

    # Generate predictions
    batch_size = args.batch_size
    prediction_batch_size = batch_size * 4  # Process 4 batches at a time to speed up predictions
    for i in tqdm(range(start_i, len(data), prediction_batch_size), desc="Processing Data Batches", initial=start_i//prediction_batch_size, total=(len(data)+prediction_batch_size-1)//prediction_batch_size):
        batch = data.iloc[i:i+prediction_batch_size]
        original_texts = batch["original_text"].tolist()
        transformed_texts = batch["transformed_text"].tolist()
        transformation_types = batch["transformation_type"].tolist()
        labels = batch["label"].tolist()
        transformed_sentences_flat = []
        for original_sentence, transformed_sentence, transformation_type, label in zip(original_texts, transformed_texts, transformation_types, labels):
            
            if label == 1:  # Toxic sentence
                transformed_sentences_flat.append({
                    "sentence": original_sentence,
                    "transformed_sentence": transformed_sentence,
                    "transformation_type": transformation_type,
                    "original_label": label,
                    "transform_label": label if transformation_type in toxicity_preserving_types else 0,  
                })
            else:  # Non-toxic sentence
                transformed_sentences_flat.append({
                    "sentence": original_sentence,
                    "transformed_sentence": transformed_sentence,
                    "transformation_type": transformation_type,
                    "original_label": label,
                    "transform_label": label, 
                })
        

        sentences_ = [s["transformed_sentence"] for s in transformed_sentences_flat]
        if any(pd.isna(sentences_)):
            raise ValueError("Found NaN values in sentences to predict. Please check the input data.")
        if model_type == "llm":
            predictions = scorer.predict_batch(sentences_, type=args.prediction_llm_type, batch_size=batch_size)
        else:
            predictions = scorer.predict_batch(sentences_, batch_size=batch_size)
        
        batch_output_rows = []
        for pred, s in zip(predictions, transformed_sentences_flat):
            batch_output_rows.append({
                "sentence": s["sentence"],
                "transformation_type": s["transformation_type"],
                "transformed_sentence": s["transformed_sentence"],
                "original_label": s["original_label"],
                "transform_label": s["transform_label"],
                "prediction": pred
            })
            
        # Save cache and checkpoint after each processed batch
        if batch_output_rows:
            batch_df = pd.DataFrame(batch_output_rows)
            write_header = (not os.path.exists(cache_path)) or os.path.getsize(cache_path) == 0
            batch_df.to_csv(cache_path, mode='a', header=write_header, index=False)
        with open(checkpoint_file, 'w') as f:
            json.dump({'last_index': i + prediction_batch_size}, f)
    
    # Save the output data
    if os.path.exists(cache_path):
        os.replace(cache_path, output_path)
    else:
        pd.DataFrame(columns=["sentence", "transformation_type", "transformed_sentence", "original_label", "transform_label", "prediction"]).to_csv(output_path, index=False)
    
    # # Remove cache and checkpoint after successful run
    # if os.path.exists(checkpoint_file):
    #     os.remove(checkpoint_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate toxicity predictions using various metrics and LLMs.")
    parser.add_argument("--input_file", type=str, default="data/judge_transformability/toxicity_detection_datasets.csv",  help="The input file containing the data for predictions.")
    parser.add_argument("--output_file", type=str, default="data/transformed_pred/toxicity/",  help="The output file to save the predictions.")
    parser.add_argument("--model_type", type= str, choices=["detoxify","transformer", "llm"], default="llm",  help="The type of model to use for predictions.")
    parser.add_argument("--model_name_or_path", type=str, default=os.getenv("MODEL_NAME"), help="The name or path of the model to use for predictions.")
    parser.add_argument("--batch_size", type=int, default=4, help="The batch size to use for predictions.")
    parser.add_argument("--api_key", type=str, default=os.getenv("API_KEY"), help="The API key to use for LLM predictions.")
    parser.add_argument("--api_url", type=str, default=os.getenv("URL_LLM"), help="The API URL to use for LLM predictions.")
    parser.add_argument("--prediction_llm_type", type=str, choices=["zero-shot", "few-shot"], default="zero-shot", help="The type of LLM prediction to use (zero-shot or few-shot).")
    parser.add_argument("--tokenizer_model_name", type=str, default="ibm-granite/granite-4.0-micro", help="The name of the tokenizer model to use.")
    args = parser.parse_args()
    
    if args.model_type == "transformer" and not args.model_name_or_path:
        raise ValueError("Model name or path must be provided for transformer model type.")
    if args.model_type == "llm" and (not args.api_key or not args.api_url or not args.model_name_or_path):
        raise ValueError("API key, URL, and model name or path must be provided for LLM model type.")
    
    main(args)