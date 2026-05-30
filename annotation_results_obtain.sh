#!/bin/bash

source .venv/bin/activate

input_paths=(
    "data/annotations/toxicity/Semantic_Consistency_DatasetToxicity/records.json"

)
model_predictions=(
    "data/judge_transformability/toxicity_detection_datasets.csv"
)
output_paths=(
    "data/annotations/toxicity/Semantic_Consistency_DatasetToxicity/annotation_report.json"
)

for i in "${!input_paths[@]}"; do
    input_path="${input_paths[i]}"
    model_prediction="${model_predictions[i]}"
    output_path="${output_paths[i]}"
    
    echo "Processing $input_path with model predictions from $model_prediction..."
    
    python src/argilla_annotation/read_annotations.py \
        --input_path "$input_path" \
        --model_predictions "$model_prediction" \
        --output_path "$output_path"
done