"""
Download processed datasets from Hugging Face Hub.

This script downloads the Semantic Consistency datasets:
- Annotations (human annotations)
- Judge transformability (transformation judgments)
- Base predictions (model predictions on original data)
- Transformed predictions (model predictions on transformed data)

Usage:
    python src/data/download_processed_data.py --hf_username YOUR_USERNAME
    
    # Download specific datasets
    python src/data/download_processed_data.py --download annotations base_pred
"""

import os
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

# Default Hugging Face repository owner (update this after uploading)
DEFAULT_HF_USERNAME = "YOUR_USERNAME"  # TODO: Update this after uploading

# Base paths
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"


def download_annotations(hf_username: str, output_dir: Path):
    """Download annotations from Hugging Face (preserves original JSON structure)."""
    print("Downloading annotations...")
    
    repo_id = f"{hf_username}/semantic-consistency-annotations"
    
    try:
        # List all files in the repo
        files = list_repo_files(repo_id=repo_id, repo_type="dataset")
        
        for file_path in files:
            # Skip non-data files
            if file_path.startswith(".") or file_path == "README.md":
                continue
            
            # Download file
            local_path = output_dir / "annotations" / file_path
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=file_path,
                repo_type="dataset",
                local_dir=output_dir / "annotations",
                local_dir_use_symlinks=False
            )
            print(f"  Downloaded {file_path}")
        
        print(f"Annotations saved to {output_dir / 'annotations'}")
        
    except Exception as e:
        print(f"Error downloading annotations: {e}")


def download_judge_transformability(hf_username: str, output_dir: Path):
    """Download judge transformability CSVs from Hugging Face."""
    print("Downloading judge transformability...")
    
    repo_id = f"{hf_username}/semantic-consistency-judge-transformability"
    
    try:
        # List all files in the repo
        files = list_repo_files(repo_id=repo_id, repo_type="dataset")
        
        judge_dir = output_dir / "judge_transformability"
        judge_dir.mkdir(parents=True, exist_ok=True)
        
        for file_path in files:
            # Skip non-CSV files
            if not file_path.endswith(".csv"):
                continue
            
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=file_path,
                repo_type="dataset",
                local_dir=judge_dir,
                local_dir_use_symlinks=False
            )
            print(f"  Downloaded {file_path}")
        
        print(f"Judge transformability saved to {judge_dir}")
        
    except Exception as e:
        print(f"Error downloading judge transformability: {e}")


def download_predictions(hf_username: str, output_dir: Path, pred_type: str):
    """Download prediction CSVs from Hugging Face."""
    print(f"Downloading {pred_type.replace('_', ' ')}...")
    
    repo_name = pred_type.replace("_", "-")
    repo_id = f"{hf_username}/semantic-consistency-{repo_name}"
    
    try:
        # List all files in the repo
        files = list_repo_files(repo_id=repo_id, repo_type="dataset")
        
        pred_dir = output_dir / pred_type
        pred_dir.mkdir(parents=True, exist_ok=True)
        
        for file_path in files:
            # Skip non-CSV files
            if not file_path.endswith(".csv"):
                continue
            
            # Create subdirectory if needed
            local_file_path = pred_dir / file_path
            local_file_path.parent.mkdir(parents=True, exist_ok=True)
            
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=file_path,
                repo_type="dataset",
                local_dir=pred_dir,
                local_dir_use_symlinks=False
            )
            print(f"  Downloaded {file_path}")
        
        print(f"{pred_type} saved to {pred_dir}")
        
    except Exception as e:
        print(f"Error downloading {pred_type}: {e}")


def download_all(hf_username: str, output_dir: Path):
    """Download all datasets."""
    download_annotations(hf_username, output_dir)
    print()
    download_judge_transformability(hf_username, output_dir)
    print()
    download_predictions(hf_username, output_dir, "base_pred")
    print()
    download_predictions(hf_username, output_dir, "transformed_pred")


def main():
    parser = argparse.ArgumentParser(description="Download Semantic Consistency datasets from Hugging Face")
    parser.add_argument("--hf_username", type=str, default=DEFAULT_HF_USERNAME,
                        help="Hugging Face username where datasets are hosted")
    parser.add_argument("--output_dir", type=str, default=str(DATA_DIR),
                        help="Output directory for downloaded data")
    parser.add_argument("--download", type=str, nargs="+",
                        default=["annotations", "judge_transformability", "base_pred", "transformed_pred"],
                        choices=["annotations", "judge_transformability", "base_pred", "transformed_pred"],
                        help="Which datasets to download")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading datasets from {args.hf_username} to {output_dir}\n")
    
    if "annotations" in args.download:
        download_annotations(args.hf_username, output_dir)
        print()
    
    if "judge_transformability" in args.download:
        download_judge_transformability(args.hf_username, output_dir)
        print()
    
    if "base_pred" in args.download:
        download_predictions(args.hf_username, output_dir, "base_pred")
        print()
    
    if "transformed_pred" in args.download:
        download_predictions(args.hf_username, output_dir, "transformed_pred")
        print()
    
    print("=== Download Complete ===")
    print(f"Data saved to: {output_dir}")


if __name__ == "__main__":
    main()
