import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))
import argparse
import json
import pandas as pd
from src.metrics.base_metrics import compute_classification_metrics, compute_continuous_metrics
from glob import glob
import os


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse base predictions")
    parser.add_argument("--predictions_path", type=str, default="data/base_pred", help="Path to the predictions files (CSV)")
    parser.add_argument("--output_path", type=str, default="data/analysis/base_pred", help="Path to save the analysis results (JSON)")
    args = parser.parse_args()

    tasks = ["meaning_preservation", "sentiment", "toxicity"]

    for task in tasks:
        print(f"Analyzing predictions for task: {task}")
        files = glob(f"{args.predictions_path}/{task}/*.csv")
        results = {}
        for file in files:
            print(f"Processing file: {file}")
            # Load predictions
            predictions_df = pd.read_csv(file)

            y_true = predictions_df["label"].tolist()
            y_pred = predictions_df["prediction"].tolist()
            # analyse if there is nan in y_true or y_pred
            if pd.isna(y_true).any() or pd.isna(y_pred).any():
                # Compute the percentage of NaN values in y_true and y_pred
                y_true_nan_percentage = pd.isna(y_true).mean() * 100
                y_pred_nan_percentage = pd.isna(y_pred).mean() * 100
                print(f"Warning: NaN values found in {file}. Skipping this file.")
                print(f"NaN percentage in y_true: {y_true_nan_percentage:.2f}%")
                print(f"NaN percentage in y_pred: {y_pred_nan_percentage:.2f}%")
                continue
            # Analyze predictions
            if task != "meaning_preservation" or "llm" in file:
                metrics = compute_classification_metrics(y_true, y_pred)
            else:        
                metrics = compute_continuous_metrics(y_true, y_pred)
            
            results[file] = metrics
        # Save results
        os.makedirs(args.output_path, exist_ok=True)
        with open(f"{args.output_path}/{task}_analysis.json", "w") as f:
            json.dump(results, f, indent=4)
        