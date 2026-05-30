import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.argilla_annotation.data_annotation_framework import DataAnnotationFramework
import argparse
import os
import json
from dotenv import load_dotenv

load_dotenv()


def _safe_dirname(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_") or "dataset"


def _clear_previous_export_files(dataset_dir: str) -> None:
    """Delete only Argilla export files to allow re-export in the same folder."""
    files_to_remove = [
        os.path.join(dataset_dir, "records.json"),
        os.path.join(dataset_dir, ".argilla", "dataset.json"),
        os.path.join(dataset_dir, ".argilla", "settings.json"),
    ]
    for file_path in files_to_remove:
        if os.path.exists(file_path):
            os.remove(file_path)


def _export_records_raw_no_suggestions(client, dataset_id: str, records_path: str, batch_size: int = 256) -> int:
    """Export records directly from the API models to bypass SDK record parsing issues."""
    exported = []
    offset = 0

    while True:
        batch = client.api.records.list(
            dataset_id=dataset_id,
            limit=batch_size,
            offset=offset,
            with_suggestions=False,
            with_responses=True,
            with_vectors=True,
        )
        if not batch:
            break

        for record_model in batch:
            if hasattr(record_model, "model_dump"):
                exported.append(record_model.model_dump())
            else:
                exported.append(record_model.dict())

        offset += len(batch)

    with open(records_path, "w", encoding="utf-8") as f:
        json.dump(exported, f, ensure_ascii=False)

    return len(exported)

if __name__ == "__main__":
    
    argparser = argparse.ArgumentParser(description="Generate PersonaHub dataset in Argilla")
    argparser.add_argument("--output_path", type=str, default="data/annotations/toxicity", help="Path to the PersonaHub dataset")
    argparser.add_argument("--argilla_url", type=str, default=os.getenv("ARGILLA_URL"), help="URL of the Argilla server")
    argparser.add_argument("--argilla_api_key", type=str, default=os.getenv("ARGILLA_API_KEY"), help="API key for the Argilla server")
    argparser.add_argument("--dataset_name", type=str, default="Semantic Consistency DatasetToxicity", help="Name of the dataset to be created in Argilla")
    argparser.add_argument("--workspace_name", type=str, default="toxicity_workspace", help="Name of the workspace to be created in Argilla")
    args = argparser.parse_args()

    argilla = DataAnnotationFramework(argilla_url=args.argilla_url, api_key=args.argilla_api_key)
    workspace = argilla.client.workspaces(name=args.workspace_name)
    datasets = list(workspace.datasets)
    os.makedirs(args.output_path, exist_ok=True)

    if args.dataset_name:
        datasets = [dataset for dataset in datasets if dataset.name == args.dataset_name]

    if not datasets:
        raise ValueError(
            f"No datasets found in workspace '{args.workspace_name}' matching name '{args.dataset_name}'."
        )

    for dataset in datasets:
        dataset_dir = os.path.join(args.output_path, _safe_dirname(dataset.name))
        os.makedirs(dataset_dir, exist_ok=True)
        _clear_previous_export_files(dataset_dir)
        records_path = os.path.join(dataset_dir, "records.json")

        # Persist dataset config first, then export records with robust fallback.
        dataset.to_disk(dataset_dir, with_records=False)

        try:
            dataset.records.to_json(path=records_path)
            print(f"Exported dataset '{dataset.name}' with suggestions to {dataset_dir}")
        except Exception as e:
            print(
                f"Warning: failed to export dataset '{dataset.name}' with suggestions. "
                f"Exporting records without suggestions. Details: {e}"
            )
            try:
                dataset.records(with_suggestions=False, with_responses=True).to_json(path=records_path)
                print(f"Exported dataset '{dataset.name}' without suggestions to {dataset_dir}")
            except Exception as fallback_error:
                print(
                    f"Warning: SDK record conversion also failed for dataset '{dataset.name}'. "
                    f"Using raw API model export. Details: {fallback_error}"
                )
                num_exported = _export_records_raw_no_suggestions(
                    client=argilla.client,
                    dataset_id=dataset.id,
                    records_path=records_path,
                )
                print(
                    f"Exported dataset '{dataset.name}' with raw API fallback "
                    f"({num_exported} records) to {dataset_dir}"
                )