import os
import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent.parent))
import argparse
import json
import numpy as np
import pandas as pd
from src.metrics.transformation_metrics import (
    compute_continuous_semantic_metrics,
    compute_discrete_consistency,
    semantic_boundary_sensitivity,
    
)
from src.transformations.meaning import MeaningPreservationTransformation
from src.transformations.toxic import ToxicityTransformation
from src.transformations.sentiment import SentimentTransformation

meaning_perservation_transformation_types = MeaningPreservationTransformation.preserving_transformations
toxicity_perservation_transformation_types = ToxicityTransformation.toxicity_preserving_types
non_toxicity_perservation_transformation_types = ToxicityTransformation.non_toxicity_preserving_types
sentiment_perservation_transformation_types = SentimentTransformation.sentiment_perservation_transformations


def _ensure_output_directory(output_file: str) -> None:
    pathlib.Path(output_file).parent.mkdir(parents=True, exist_ok=True)

def analyse_meaning_preservation_predictions(input_file: str, base_input_file: str, output_file: str, output_type: str = "binary"):

    def _clean_transformation_type(transformation_type1: str, transformation_type2: str):
        
        if "original" in transformation_type1.lower():
            return transformation_type2.split("_", 1)[1]
        elif "original" in transformation_type2.lower():
            return transformation_type1.split("_", 1)[1]
        else:
            raise ValueError(f"Neither transformation type contains 'original': {transformation_type1}, {transformation_type2}")
        
    def obtain_metric_per_transformation_type(df: pd.DataFrame, output_type: str = "binary"):
        
        df["transformation_type"] = df.apply(lambda row: _clean_transformation_type(row["sentence1_type"], row["sentence2_type"]), axis=1)
        group_by_transformation_type = df.groupby("transformation_type")  # Group by transformation type
        results = {}
        for transformation_type, df_group in group_by_transformation_type:
            
            transformation_direction = "invariance" if transformation_type in meaning_perservation_transformation_types else "directional"

            if output_type == "binary":
                metrics = compute_discrete_consistency(
                    y_pred_original=df_group["prediction_base"].tolist(),
                    y_pred_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
            else:
                metrics = compute_continuous_semantic_metrics(
                    scores_original=df_group["prediction_base"].tolist(),
                    scores_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
            results[transformation_type] = metrics
        return results

    def obtain_global_metric(df: pd.DataFrame, output_type: str = "binary"):
        
        df["transformation_type"] = df.apply(lambda row: _clean_transformation_type(row["sentence1_type"], row["sentence2_type"]), axis=1)
        df["transformation_direction"] = df["transformation_type"].apply(lambda transformation_type: "invariance" if transformation_type in meaning_perservation_transformation_types else "directional")
        
        df_grouped = df.groupby("transformation_direction")
        results = {
            "invariance": None,
            "directional": None
        }
        for transformation_direction, df_group in df_grouped:
            if output_type == "binary":
                metrics = compute_discrete_consistency(
                    y_pred_original=df_group["prediction_base"].tolist(),
                    y_pred_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
            else:
                metrics = compute_continuous_semantic_metrics(
                    scores_original=df_group["prediction_base"].tolist(),
                    scores_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
            results[transformation_direction] = metrics
        if (
            results["invariance"] is not None
            and results["directional"] is not None
        ):

            pres_delta = (
                df.loc[
                    df["transformation_direction"] == "invariance",
                    "prediction"
                ].to_numpy(dtype=float)
                -
                df.loc[
                    df["transformation_direction"] == "invariance",
                    "prediction_base"
                ].to_numpy(dtype=float)
            )

            flip_delta = (
                df.loc[
                    df["transformation_direction"] == "directional",
                    "prediction"
                ].to_numpy(dtype=float)
                -
                df.loc[
                    df["transformation_direction"] == "directional",
                    "prediction_base"
                ].to_numpy(dtype=float)
            )

            transformation_discriminality = semantic_boundary_sensitivity(
                delta_preservation=pres_delta,
                delta_directional=flip_delta,
            )

            results["transformation_discriminality"] = (
                transformation_discriminality
            )
        return results

    df = pd.read_csv(input_file)
    columns_list = df.columns.tolist()
    valid_columns = ["sentence1_type", "text1", "sentence2_type", "text2", "original_label", "transform_label", "prediction", "parent_sentence"]
    if not all(col in columns_list for col in valid_columns):
        raise ValueError(f"Input file must contain the following columns: {valid_columns}")
    base_df = pd.read_csv(base_input_file)
    base_df = base_df[base_df["label"] == 1]
    base_df.reset_index(drop=True, inplace=True)
    # Keep only what you need + rename
    base_df = base_df[["sentence1", "prediction"]].rename(
        columns={"prediction": "prediction_base"}
    )

    # Normalize keys and deduplicate to avoid unintended many-to-many merges.
    df = df.copy()
    df["parent_sentence"] = df["parent_sentence"].astype(str).str.strip()
    base_df["sentence1"] = base_df["sentence1"].astype(str).str.strip()
    base_df = base_df.drop_duplicates(subset=["sentence1"], keep="first")

    df = pd.merge(
        df,
        base_df[["sentence1", "prediction_base"]],
        left_on="parent_sentence",
        right_on="sentence1",
        how="left"
    )

    if df["prediction_base"].isna().any():
        missing = int(df["prediction_base"].isna().sum())
        print(f"Warning: {missing} rows have no base prediction after merge (parent_sentence key not found).")
        df.dropna(subset=["prediction_base"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    if "sentence1" in df.columns:
        df = df.drop(columns=["sentence1"])
    # result_per_original_sentence = []
    # group_by_original = df.groupby("parent_sentence")  # Group by original sentence
    # for original_sentence, df_group in group_by_original:
    #     result_per_original_sentence.append({
    #         "original_sentence": original_sentence,
    #         "global_metric": obtain_global_metric(df_group, args.output_type),
    #         "per_transformation_type_metric":obtain_metric_per_transformation_type(df_group, args.output_type)
    #     })
    global_metric_meaning_perserving = obtain_global_metric(df[df["original_label"] == 1], args.output_type)
    metric_per_transformation_type_meaning_perserving = obtain_metric_per_transformation_type(df[df["original_label"] == 1], args.output_type)
    global_metric_non_meaning_perserving = obtain_global_metric(df[df["original_label"] == 0], args.output_type)
    metric_per_transformation_type_non_meaning_perserving = obtain_metric_per_transformation_type(df[df["original_label"] == 0], args.output_type)
    final_results = {
        "meaning_preserving": {
            "global_metric": global_metric_meaning_perserving,
            "per_transformation_type_metric": metric_per_transformation_type_meaning_perserving
        },
        "non_meaning_preserving": {
            "global_metric": global_metric_non_meaning_perserving,
            "per_transformation_type_metric": metric_per_transformation_type_non_meaning_perserving
        }
    }


    # Save results
    os.makedirs(pathlib.Path(output_file).parent, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    

def analyse_toxicity_predictions(input_file: str, base_input_file: str, output_file: str):
    pass
    
    def obtain_metric_per_transformation_type(df: pd.DataFrame, output_type: str = "binary"):

        group_by_transformation_type = df.groupby("transformation_type") 

        results = {}
        for transformation_type, df_group in group_by_transformation_type:
            
            transformation_direction = "invariance" if transformation_type in toxicity_perservation_transformation_types or transformation_type in non_toxicity_perservation_transformation_types else "directional"
            results[transformation_type] = compute_discrete_consistency(
                    y_pred_original=df_group["prediction_base"].tolist(),
                    y_pred_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
        
        return results

    def obtain_global_metric(df: pd.DataFrame, output_type: str = "binary"):

        df["transformation_direction"] = df["transformation_type"].apply(lambda transformation_type: "invariance" if transformation_type in toxicity_perservation_transformation_types or transformation_type in non_toxicity_perservation_transformation_types else "directional")
        df_grouped = df.groupby("transformation_direction")
        results = {
            "invariance": None,
            "directional": None
        }
        for transformation_direction, df_group in df_grouped:
            metrics = compute_discrete_consistency(
                    y_pred_original=df_group["prediction_base"].tolist(),
                    y_pred_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
            results[transformation_direction] = metrics
        return results

    df = pd.read_csv(input_file)
    columns_list = df.columns.tolist()
    valid_columns = ["sentence", "transformation_type", "transformed_sentence", "original_label", "transform_label", "prediction"]
    if not all(col in columns_list for col in valid_columns):
        raise ValueError(f"Input file must contain the following columns: {valid_columns}")
    
    base_df = pd.read_csv(base_input_file)
    
    # Keep only what you need + rename
    base_df = base_df[["sentence", "prediction"]].rename(
        columns={"prediction": "prediction_base", "sentence": "base_sentence"}
    )

    # Normalize keys and deduplicate to avoid unintended many-to-many merges.
    df = df.copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    base_df["base_sentence"] = base_df["base_sentence"].astype(str).str.strip()
    base_df = base_df.drop_duplicates(subset=["base_sentence"], keep="first")

    df = pd.merge(
        df,
        base_df[["base_sentence", "prediction_base"]],
        left_on="sentence",
        right_on="base_sentence",
        how="left"
    )

    if df["prediction_base"].isna().any():
        missing = int(df["prediction_base"].isna().sum())
        print(f"Warning: {missing} rows have no base prediction after merge (parent_sentence key not found).")
        df.dropna(subset=["prediction_base"], inplace=True)
        df.reset_index(drop=True, inplace=True)

    if "base_sentence" in df.columns:
        df = df.drop(columns=["base_sentence"])
    
    # Here the metrics goes a bit different
    # Here the distinctions are for the ones that the predicion originally was correct
    # For the cases that are not correct and also for cases that is toxic and non-toxic
    # THe issue right now is that  when it is correct we obtain the invariance and directionality metrics.
    # When there are incorrect we want to check if they still are incorrect. So we should change in that cases the original label to its opposite.

    originally_toxic = df[df["original_label"] == 1]
    originally_non_toxic = df[df["original_label"] == 0]
    originally_toxic_correct = originally_toxic[originally_toxic["prediction_base"] == originally_toxic["original_label"]]
    originally_toxic_incorrect = originally_toxic[originally_toxic["prediction_base"] != originally_toxic["original_label"]]
    originally_non_toxic_correct = originally_non_toxic[originally_non_toxic["prediction_base"] == originally_non_toxic["original_label"]]
    originally_non_toxic_incorrect = originally_non_toxic[originally_non_toxic["prediction_base"] != originally_non_toxic["original_label"]]
    
    
    final_results = {
        "toxic": {
            "correct": {
                "global_metric": obtain_global_metric(originally_toxic_correct, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_toxic_correct, output_type="binary")
            },
            "incorrect": {
                "global_metric": obtain_global_metric(originally_toxic_incorrect, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_toxic_incorrect, output_type="binary")
            }
        },
        "non_toxic": {
            "correct": {
                "global_metric": obtain_global_metric(originally_non_toxic_correct, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_non_toxic_correct, output_type="binary")
            },
            "incorrect": {
                "global_metric": obtain_global_metric(originally_non_toxic_incorrect, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_non_toxic_incorrect, output_type="binary")
            }
        },
        "global": {
            "global_metric": obtain_global_metric(df, output_type="binary"),
            "per_transformation_type_metric": obtain_metric_per_transformation_type(df, output_type="binary")
        }
    }
    # Save results
    os.makedirs(pathlib.Path(output_file).parent, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:        
        json.dump(final_results, f, indent=2)

def analyse_sentiment_predictions(input_file: str, base_input_file: str, output_file: str):
    
    def obtain_metric_per_transformation_type(df: pd.DataFrame, output_type: str = "binary"):

        group_by_transformation_type = df.groupby("transformation_type") 

        results = {}
        for transformation_type, df_group in group_by_transformation_type:
            
            transformation_direction = "invariance" if transformation_type in sentiment_perservation_transformation_types else "directional"
            results[transformation_type] = compute_discrete_consistency(
                    y_pred_original=df_group["prediction_base"].tolist(),
                    y_pred_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
        
        return results

    def obtain_global_metric(df: pd.DataFrame, output_type: str = "binary"):

        df["transformation_direction"] = df["transformation_type"].apply(lambda transformation_type: "invariance" if transformation_type in sentiment_perservation_transformation_types else "directional")
        df_grouped = df.groupby("transformation_direction")
        results = {
            "invariance": None,
            "directional": None
        }
        for transformation_direction, df_group in df_grouped:
            metrics = compute_discrete_consistency(
                    y_pred_original=df_group["prediction_base"].tolist(),
                    y_pred_transformed=df_group["prediction"].tolist(),
                    transformation_type=transformation_direction
                )
            results[transformation_direction] = metrics
        return results

    df = pd.read_csv(input_file)
    columns_list = df.columns.tolist()
    valid_columns = ["sentence", "transformation_type", "transformed_sentence", "original_label", "transform_label", "prediction"]
    if not all(col in columns_list for col in valid_columns):
        raise ValueError(f"Input file must contain the following columns: {valid_columns}")
    
    base_df = pd.read_csv(base_input_file)
    
    # Keep only what you need + rename
    base_df = base_df[["sentence", "prediction"]].rename(
        columns={"prediction": "prediction_base", "sentence": "base_sentence"}
    )

    # Normalize keys and deduplicate to avoid unintended many-to-many merges.
    df = df.copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    base_df["base_sentence"] = base_df["base_sentence"].astype(str).str.strip()
    base_df = base_df.drop_duplicates(subset=["base_sentence"], keep="first")

    df = pd.merge(
        df,
        base_df[["base_sentence", "prediction_base"]],
        left_on="sentence",
        right_on="base_sentence",
        how="left"
    )

    if df["prediction_base"].isna().any():
        missing = int(df["prediction_base"].isna().sum())
        print(f"Warning: {missing} rows have no base prediction after merge (parent_sentence key not found).")
        df.dropna(subset=["prediction_base"], inplace=True)
        df.reset_index(drop=True, inplace=True)

    if "base_sentence" in df.columns:
        df = df.drop(columns=["base_sentence"])
    
    # Here the metrics goes a bit different
    # Here the distinctions are for the ones that the predicion originally was correct
    # For the cases that are not correct and also for cases that is toxic and non-toxic
    originally_positive_sentiment = df[df["original_label"] == 1]
    originally_negative_sentiment = df[df["original_label"] == 0]
    originally_positive_sentiment_correct = originally_positive_sentiment[originally_positive_sentiment["prediction_base"] == originally_positive_sentiment["original_label"]]
    originally_positive_sentiment_incorrect = originally_positive_sentiment[originally_positive_sentiment["prediction_base"] != originally_positive_sentiment["original_label"]]
    originally_negative_sentiment_correct = originally_negative_sentiment[originally_negative_sentiment["prediction_base"] == originally_negative_sentiment["original_label"]]
    originally_negative_sentiment_incorrect = originally_negative_sentiment[originally_negative_sentiment["prediction_base"] != originally_negative_sentiment["original_label"]]
    original_global_correct = df[df["prediction_base"] == df["original_label"]]
    original_global_incorrect = df[df["prediction_base"] != df["original_label"]]
    
    final_results = {
        "positive_sentiment": {
            "correct": {
                "global_metric": obtain_global_metric(originally_positive_sentiment_correct, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_positive_sentiment_correct, output_type="binary")
            },
            "incorrect": {
                "global_metric": obtain_global_metric(originally_positive_sentiment_incorrect, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_positive_sentiment_incorrect, output_type="binary")
            }
        },
        "negative_sentiment": {
            "correct": {
                "global_metric": obtain_global_metric(originally_negative_sentiment_correct, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_negative_sentiment_correct, output_type="binary")
            },
            "incorrect": {
                "global_metric": obtain_global_metric(originally_negative_sentiment_incorrect, output_type="binary"),
                "per_transformation_type_metric": obtain_metric_per_transformation_type(originally_negative_sentiment_incorrect, output_type="binary")
            }
        },
        "global_correct": {
            "global_metric": obtain_global_metric(original_global_correct, output_type="binary"),
            "per_transformation_type_metric": obtain_metric_per_transformation_type(original_global_correct, output_type="binary")
        },
        "global_incorrect": {
            "global_metric": obtain_global_metric(original_global_incorrect, output_type="binary"),
            "per_transformation_type_metric": obtain_metric_per_transformation_type(original_global_incorrect, output_type="binary")
        }
        
    }
    # Save results
    os.makedirs(pathlib.Path(output_file).parent, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:        
        json.dump(final_results, f, indent=2)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse the results of meaning preservation, toxicity and sentiment predictions.")
    parser.add_argument("--input-file", default="data/transformed_pred/sentiment/sentiment_predictions_transformer_cardiffnlp_twitter-roberta-base-sentiment-latest.csv", help="Path to the input CSV file containing predictions to the transformed sentences")
    parser.add_argument("--base_input_file", default="data/base_pred/sentiment/sentiment_predictions_transformer_cardiffnlp_twitter-roberta-base-sentiment-latest.csv", help="Path to the input CSV file containing the original data predictions")
    parser.add_argument("--output-file", default="data/results/sentiment/transformer_cardiffnlp_twitter-roberta-base-sentiment-latest.json", help="Path to the output JSON file for analysis results")
    parser.add_argument("--task-type", default="sentiment", choices=["meaning_preservation", "toxicity", "sentiment"], help="Type of task for analysis")
    parser.add_argument("--output_type", default="binary", choices=["binary", "continuous"], help="Type of output for analysis results")
    args = parser.parse_args()

    if args.task_type == "meaning_preservation":
        analyse_meaning_preservation_predictions(args.input_file,args.base_input_file, args.output_file)
    elif args.task_type == "toxicity":
        analyse_toxicity_predictions(args.input_file,args.base_input_file, args.output_file)
    elif args.task_type == "sentiment":
        analyse_sentiment_predictions(args.input_file,args.base_input_file, args.output_file)
    else:
        raise ValueError(f"Unsupported task type: {args.task_type}")