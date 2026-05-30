"""
Upload processed datasets to Hugging Face Hub.

This script uploads the following datasets:
- Annotations (human annotations from Argilla)
- Judge transformability (transformation judgments)
- Base predictions (model predictions on original data)
- Transformed predictions (model predictions on transformed data)

Usage:
    python src/data/upload_to_huggingface.py --hf_username YOUR_USERNAME
    
Before running, set HF_TOKEN in your .env file with a Hugging Face write token.
"""

import os
import sys
import argparse
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo, upload_file
from datasets import Dataset, DatasetDict

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"


def upload_annotations(hf_username: str, token: str, private: bool = False):
    """Upload annotations as JSON files (preserves original format)."""
    print("\n=== Uploading Annotations ===")
    
    repo_id = f"{hf_username}/semantic-consistency-annotations"
    api = HfApi()
    
    # Create repo
    try:
        create_repo(repo_id=repo_id, token=token, repo_type="dataset", private=private, exist_ok=True)
    except Exception as e:
        print(f"Note: {e}")
    
    task_map = {
        "sentiment": "Semantic_Consistency_DatasetSentiment",
        "toxicity": "Semantic_Consistency_DatasetToxicity", 
        "meaning": "Semantic_Consistency_DatasetMeaning"
    }
    
    for task, folder_name in task_map.items():
        base_path = DATA_DIR / "annotations" / task / folder_name
        
        # Upload records.json
        records_path = base_path / "records.json"
        if records_path.exists():
            api.upload_file(
                path_or_fileobj=str(records_path),
                path_in_repo=f"{task}/{folder_name}/records.json",
                repo_id=repo_id,
                repo_type="dataset",
                token=token
            )
            print(f"  Uploaded {task}/records.json")
        
        # Upload report.json if exists
        report_path = base_path / "report.json"
        if report_path.exists():
            api.upload_file(
                path_or_fileobj=str(report_path),
                path_in_repo=f"{task}/{folder_name}/report.json",
                repo_id=repo_id,
                repo_type="dataset",
                token=token
            )
            print(f"  Uploaded {task}/report.json")
        
        # Upload .argilla folder contents
        argilla_path = base_path / ".argilla"
        if argilla_path.exists():
            for file in argilla_path.glob("*.json"):
                api.upload_file(
                    path_or_fileobj=str(file),
                    path_in_repo=f"{task}/{folder_name}/.argilla/{file.name}",
                    repo_id=repo_id,
                    repo_type="dataset",
                    token=token
                )
                print(f"  Uploaded {task}/.argilla/{file.name}")
    
    print(f"Annotations uploaded to https://huggingface.co/datasets/{repo_id}")


def upload_judge_transformability(hf_username: str, token: str, private: bool = False):
    """Upload judge transformability CSVs."""
    print("\n=== Uploading Judge Transformability ===")
    
    repo_id = f"{hf_username}/semantic-consistency-judge-transformability"
    api = HfApi()
    
    # Create repo
    try:
        create_repo(repo_id=repo_id, token=token, repo_type="dataset", private=private, exist_ok=True)
    except Exception as e:
        print(f"Note: {e}")
    
    judge_dir = DATA_DIR / "judge_transformability"
    if not judge_dir.exists():
        print("Warning: judge_transformability directory not found")
        return
    
    for csv_file in judge_dir.glob("*.csv"):
        api.upload_file(
            path_or_fileobj=str(csv_file),
            path_in_repo=csv_file.name,
            repo_id=repo_id,
            repo_type="dataset",
            token=token
        )
        print(f"  Uploaded {csv_file.name}")
    
    print(f"Judge transformability uploaded to https://huggingface.co/datasets/{repo_id}")


def upload_predictions(hf_username: str, token: str, pred_type: str, private: bool = False):
    """Upload prediction CSVs (base_pred or transformed_pred)."""
    print(f"\n=== Uploading {pred_type.replace('_', ' ').title()} ===")
    
    repo_name = pred_type.replace("_", "-")
    repo_id = f"{hf_username}/semantic-consistency-{repo_name}"
    api = HfApi()
    
    # Create repo
    try:
        create_repo(repo_id=repo_id, token=token, repo_type="dataset", private=private, exist_ok=True)
    except Exception as e:
        print(f"Note: {e}")
    
    pred_dir = DATA_DIR / pred_type
    if not pred_dir.exists():
        print(f"Warning: {pred_type} directory not found")
        return
    
    # Upload all CSV files preserving directory structure
    for task_dir in pred_dir.iterdir():
        if not task_dir.is_dir():
            continue
        
        for csv_file in task_dir.glob("*.csv"):
            # Skip checkpoint and cache files
            if "checkpoint" in csv_file.name or "cache" in csv_file.name:
                continue
            
            api.upload_file(
                path_or_fileobj=str(csv_file),
                path_in_repo=f"{task_dir.name}/{csv_file.name}",
                repo_id=repo_id,
                repo_type="dataset",
                token=token
            )
            print(f"  Uploaded {task_dir.name}/{csv_file.name}")
    
    print(f"{pred_type} uploaded to https://huggingface.co/datasets/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Upload datasets to Hugging Face Hub")
    parser.add_argument("--hf_username", type=str, default=os.getenv("HF_USERNAME"),
                        help="Hugging Face username")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN"),
                        help="Hugging Face write token")
    parser.add_argument("--private", action="store_true", default=False,
                        help="Make datasets private")
    parser.add_argument("--upload", type=str, nargs="+", 
                        default=["annotations", "judge_transformability", "base_pred", "transformed_pred"],
                        choices=["annotations", "judge_transformability", "base_pred", "transformed_pred"],
                        help="Which datasets to upload")
    args = parser.parse_args()
    
    if not args.hf_token:
        raise ValueError("HF_TOKEN must be set in .env or passed as --hf_token")
    if not args.hf_username:
        raise ValueError("HF_USERNAME must be set in .env or passed as --hf_username")
    
    if "annotations" in args.upload:
        upload_annotations(args.hf_username, args.hf_token, args.private)
    
    if "judge_transformability" in args.upload:
        upload_judge_transformability(args.hf_username, args.hf_token, args.private)
    
    if "base_pred" in args.upload:
        upload_predictions(args.hf_username, args.hf_token, "base_pred", args.private)
    
    if "transformed_pred" in args.upload:
        upload_predictions(args.hf_username, args.hf_token, "transformed_pred", args.private)
    
    print("\n=== Upload Complete ===")
    print(f"Datasets available at: https://huggingface.co/{args.hf_username}")


if __name__ == "__main__":
    main()
