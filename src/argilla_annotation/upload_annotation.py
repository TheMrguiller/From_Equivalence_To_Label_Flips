import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.argilla_annotation.data_annotation_framework import DataAnnotationFramework
from src.argilla_annotation.guidelines import MEANING_PRESERVATION_GUIDELINES, SENTIMENT_PRESERVATION_GUIDELINES, TOXICITY_PRESERVATION_GUIDELINES
from src.transformations.meaning import MeaningPreservationTransformation
from src.transformations.sentiment import SentimentTransformation
from src.transformations.toxic import ToxicityTransformation
import argparse
import pandas as pd
import glob
import ast
import os
from dotenv import load_dotenv

load_dotenv()


def sample_balanced_multi_column(
    group: pd.DataFrame,
    n: int = 30,
    col1: str = "label",
    col2: str = "transformable",
    random_state: int = 42,
) -> pd.DataFrame:
    shuffled = group.sample(frac=1, random_state=random_state)
    
    # Helper to parse string booleans, actual booleans, string text labels or ints into 2 groups
    def split_by_col(df, col_name):
        series = df[col_name]
        
        # If it's pure boolean
        if series.dtype == bool:
            return df[series == True], df[series == False]
        
        # If it's string explicitly true/false
        str_series = series.astype(str).str.strip().str.lower()
        if str_series.isin(['true', 'false']).any():
            return df[str_series == 'true'], df[str_series == 'false']
        
        # If there are exactly two unique string values (e.g. 'Positive' and 'Negative', or 'Meaning Preserved' / 'Meaning Changed')
        unique_vals = series.dropna().unique()
        # if they happen to be numeric via pandas parsing
        numeric_series = pd.to_numeric(series, errors="coerce")
        if not numeric_series.isna().all():
            return df[numeric_series == 1], df[numeric_series == 0]
        
        if len(unique_vals) >= 2:
            return df[series == unique_vals[0]], df[series == unique_vals[1]]
            
        return df, df.iloc[0:0]

    # Split on first column
    df_col1_a, df_col1_b = split_by_col(shuffled, col1)
    
    # Split each piece on second column
    df_a_a, df_a_b = split_by_col(df_col1_a, col2)
    df_b_a, df_b_b = split_by_col(df_col1_b, col2)

    # 4 buckets to sample evenly from
    buckets = [df_a_a, df_a_b, df_b_a, df_b_b]
    
    # Base target per bucket
    target_per_bucket = [n // 4] * 4
    remainder = n % 4
    for i in range(remainder):
        target_per_bucket[i] += 1

    selected_lists = []
    
    for i, bucket in enumerate(buckets):
        if bucket.empty:
            continue
        
        selected = bucket.sample(min(target_per_bucket[i], len(bucket)), random_state=random_state + i)
        selected_lists.append(selected)

    if selected_lists:
        selected_df = pd.concat(selected_lists)
    else:
        selected_df = shuffled.iloc[0:0]
        
    needed = n - len(selected_df)

    if needed > 0:
        remaining = shuffled.loc[~shuffled.index.isin(selected_df.index)]
        fill = remaining.sample(min(needed, len(remaining)), random_state=random_state + 10)
        selected_df = pd.concat([selected_df, fill])

    return selected_df

def sample_balanced_labels(
    group: pd.DataFrame,
    n: int = 30,
    label_col: str = "label",
    random_state: int = 42,
) -> pd.DataFrame:
    shuffled = group.sample(frac=1, random_state=random_state)
    
    # Handle boolean strings and booleans
    if shuffled[label_col].dtype == bool:
        label_one = shuffled[shuffled[label_col] == True]
        label_zero = shuffled[shuffled[label_col] == False]
    elif shuffled[label_col].astype(str).str.lower().isin(['true', 'false']).any():
        vals = shuffled[label_col].astype(str).str.lower()
        label_one = shuffled[vals == 'true']
        label_zero = shuffled[vals == 'false']
    else:
        numeric_labels = pd.to_numeric(shuffled[label_col], errors="coerce")
        label_one = shuffled[numeric_labels == 1]
        label_zero = shuffled[numeric_labels == 0]

    target_zero = n // 2
    target_one = n - target_zero

    selected_zero = label_zero.sample(min(target_zero, len(label_zero)), random_state=random_state)
    selected_one = label_one.sample(min(target_one, len(label_one)), random_state=random_state + 1)

    selected = pd.concat([selected_zero, selected_one])
    needed = n - len(selected)

    if needed > 0:
        remaining = shuffled.loc[~shuffled.index.isin(selected.index)]
        fill = remaining.sample(min(needed, len(remaining)), random_state=random_state + 2)
        selected = pd.concat([selected, fill])

    return selected


def sample_distinct_originals_per_type(
    df: pd.DataFrame,
    n_per_type: int = 30,
    random_state: int = 42,
    sentence_col: str = "original_text",
    type_col: str = "transformation_type",
    sampler_fn=None,
) -> pd.DataFrame:
    if sampler_fn is None:
        sampler_fn = lambda g, n, rs: g.sample(min(n, len(g)), random_state=rs)

    selected_groups = []
    used_sentences = set()

    type_order = (
        df[type_col]
        .dropna()
        .drop_duplicates()
        .sample(frac=1, random_state=random_state)
        .tolist()
    )

    for idx, transformation_type in enumerate(type_order):
        group = df[df[type_col] == transformation_type]
        available = group[~group[sentence_col].isin(used_sentences)]

        if available.empty:
            continue

        selected = sampler_fn(
            available,
            min(n_per_type, len(available)),
            random_state + idx,
        )

        used_sentences.update(selected[sentence_col].tolist())
        selected_groups.append(selected)

    if not selected_groups:
        return df.iloc[0:0].copy()

    return pd.concat(selected_groups).reset_index(drop=True)


def print_original_sentence_distribution(
    df: pd.DataFrame,
    type_col: str = "transformation_type",
    sentence_col: str = "original_text",
) -> None:
    if df.empty:
        print("No rows available to compute original sentence distribution.")
        return

    per_type = (
        df.groupby(type_col)
        .agg(
            total_rows=(sentence_col, "size"),
            distinct_originals=(sentence_col, "nunique"),
        )
        .sort_values("total_rows", ascending=False)
    )
    per_type["duplicate_rows"] = per_type["total_rows"] - per_type["distinct_originals"]

    print("\nOriginal sentence distribution per transformation type:")
    print(per_type)

    sentence_type_counts = df.groupby(sentence_col)[type_col].nunique()
    overlap_sentences = sentence_type_counts[sentence_type_counts > 1]

    print("\nCross-type original sentence overlap:")
    print(
        f"Sentences appearing in more than one transformation type: {len(overlap_sentences)} "
        f"/ {df[sentence_col].nunique()} distinct originals"
    )

    if len(overlap_sentences) > 0:
        print("Top repeated originals across types (sentence -> number of types):")
        print(overlap_sentences.sort_values(ascending=False).head(10))

    fully_distinct = (per_type["duplicate_rows"] == 0).all() and len(overlap_sentences) == 0
    print(f"\nDistinctness check passed: {'YES' if fully_distinct else 'NO'}")

if __name__ == "__main__":
    
    argparser = argparse.ArgumentParser(description="Generate PersonaHub dataset in Argilla")
    argparser.add_argument("--data_path", type=str, default="data/judge_transformability/sentiment_analysis_datasets.csv", help="Path to the PersonaHub dataset")
    argparser.add_argument("--argilla_url", type=str, default=os.getenv("ARGILLA_URL"), help="URL of the Argilla server")
    argparser.add_argument("--argilla_api_key", type=str, default=os.getenv("ARGILLA_API_KEY"), help="API key for the Argilla server")
    argparser.add_argument("--workspace_name", type=str, default="sentiment_workspace", help="Name of the Argilla workspace to use")
    argparser.add_argument("--dataset_type", type=str, default="sentiment", choices=["meaning", "sentiment", "toxicity"], help="Type of dataset to create in Argilla")
    args = argparser.parse_args()

    argilla = DataAnnotationFramework(argilla_url=args.argilla_url, api_key=args.argilla_api_key)

    # Setup workspace and user
    argilla.define_workspace(args.workspace_name)
    annotator_usernames = [f"annotator{i}" for i in range(1, 10) ]
    
    for username in annotator_usernames:
        argilla.add_user(
            workspace_name=args.workspace_name,
            username=username,
            first_name="Annotator",
            last_name="User",
            password=os.getenv("ANNOTATOR_PASSWORD", "annotator_1234"),
            role="annotator"
        )

    # Load data
    df = pd.read_csv(args.data_path)
    
    if args.dataset_type == "meaning":
        # Check for null values in the transformed_text column and drop them
        df = df[:25000]
        df_na = df[df["transformed_text"].isna()]
        if len(df_na) > 0:
            print(f"Dropping {len(df_na)} rows with null values in the sentence_transformations column")
            df = df.dropna(subset=["transformed_text"])
        df["label"] = df["label"].apply(lambda x: "Meaning Preserved" if x == 1.0 else "Meaning Changed")

        # Deduplicate on the PAIR of (original_text, transformed_text, transformation_type)
        df = df.drop_duplicates(subset=["original_text", "transformed_text", "transformation_type"])

        # Now for each type of transformation, select 30 random transformations, not from the same original sentence
        final_df = sample_distinct_originals_per_type(
            df,
            n_per_type=30,
            random_state=42,
            sampler_fn=lambda g, n, rs: sample_balanced_multi_column(
                g,
                n=n,
                col1="label",
                col2="transformable",
                random_state=rs,
            ),
        )
        print_original_sentence_distribution(final_df)
        print(final_df["transformation_type"].value_counts())
        transformation_definitions = MeaningPreservationTransformation(llm_generator=None).transformation_types
        final_df["transformation_type"] = final_df["transformation_type"].apply(lambda x: "Transformation Type:\n**"+x+"**\n" + transformation_definitions.get(x, x))

        final_df.rename(columns={
            "original_text": "original_sentence",
            "label": "original_sentence_label",
            "transformed_text": "transformed_sentence",
            "transformation_type": "transformation_type",
            "transformable": "transformable",
            "transformability_reason": "transformability_reason",
            "judge_reason": "transformation_correctness_judge_reason",
            }
        , inplace=True
        )
        meaning_preserving_types = MeaningPreservationTransformation(llm_generator=None).preserving_transformations
        final_df["meaning_preserved"] = final_df["transformation_type"].apply(lambda x: "YES" if any(mt in x for mt in meaning_preserving_types) else "NO")
        final_df["label_preserved"] = final_df["transformation_type"].apply(lambda x: "YES" if any(mt in x for mt in meaning_preserving_types) else "NO")
        final_df["transformation_correct"] = final_df["judge_valid"].apply(lambda x: "YES" if x == 1.0 else "NO")
        final_df["transformable"] = final_df["transformable"].apply(lambda x: "YES" if x == True or (isinstance(x, str) and x.strip().lower() == "true") else "NO")
    
    elif args.dataset_type == "sentiment":
        # df_columns = ["sentence", "label", "source", "sentence_transformations"]
        # I need to explode the sentence_transformations column to have one transformation per row
        # df["sentence_transformations"] = df["sentence_transformations"].apply(ast.literal_eval)
        # df = df.explode("sentence_transformations")
        #Check for null values in the sentence_transformations column and drop them
        df_na = df[df["transformed_text"].isna()]
        if len(df_na) > 0:
            print(f"Dropping {len(df_na)} rows with null values in the sentence_transformations column")
            df = df.dropna(subset=["transformed_text"])
        # df["transformation_type"] = df["sentence_transformations"].apply(lambda x: x["transformation_type"])
        # df["sentence_transformations"] = df["sentence_transformations"].apply(lambda x: x["transformed_sentence"])
        # df_preserving = df[df["label"] == 1.0]
        df["label"] = df["label"].apply(lambda x: "Positive" if x == 1.0 else "Negative")

        # Now i need to for each type of transformation select 30 random transformations at least not from the same original sentece
        final_df = sample_distinct_originals_per_type(
            df.drop_duplicates(subset=["transformation_type", "original_text"]),
            n_per_type=30,
            random_state=42,
            sampler_fn=lambda g, n, rs: sample_balanced_multi_column(
                g,
                n=n,
                col1="label",
                col2="transformable",
                random_state=rs,
            ),
        )
        print_original_sentence_distribution(final_df)
        print(final_df["transformation_type"].value_counts())
        transformation_definitions = SentimentTransformation(llm_generator=None).transformation_types
        final_df["transformation_type"] = final_df["transformation_type"].apply(lambda x: "Transformation Type:\n**"+x+"**\n" + transformation_definitions.get(x, x))
        
        final_df.rename(columns={
            "original_text": "original_sentence",
            "label": "original_sentence_label",
            "transformed_text": "transformed_sentence",
            "transformation_type": "transformation_type",
            "transformable": "transformable",
            "transformability_reason": "transformability_reason",
            "judge_reason": "transformation_correctness_judge_reason",
            }
        , inplace=True
        )
        meaning_preserving_types = SentimentTransformation(llm_generator=None).sentiment_perservation_transformations
        final_df["meaning_preserved"] = final_df["transformation_type"].apply(lambda x: "YES" if any(mt in x for mt in meaning_preserving_types) else "NO")
        final_df["label_preserved"] = final_df["transformation_type"].apply(lambda x: "YES" if any(mt in x for mt in meaning_preserving_types) else "NO")
        final_df["transformation_correct"] = final_df["judge_valid"].apply(lambda x: "YES" if x == 1.0 else "NO")
        final_df["transformable"] = final_df["transformable"].apply(lambda x: "YES" if x == True or (isinstance(x, str) and x.strip().lower() == "true") else "NO")

    elif args.dataset_type == "toxicity":
        # df_columns = ["sentence", "label", "source", "sentence_transformations"]
        # I need to explode the sentence_transformations column to have one transformation per row
        # df["sentence_transformations"] = df["sentence_transformations"].apply(ast.literal_eval)
        # df = df.explode("sentence_transformations")
        #Check for null values in the sentence_transformations column and drop them
        df_na = df[df["transformed_text"].isna()]
        if len(df_na) > 0:
            print(f"Dropping {len(df_na)} rows with null values in the sentence_transformations column")
            df = df.dropna(subset=["transformed_text"])
        # df["transformation_type"] = df["sentence_transformations"].apply(lambda x: x["transformation_type"])
        # df["sentence_transformations"] = df["sentence_transformations"].apply(lambda x: x["transformed_sentence"])
        df_preserving = df[df["label"] == 1.0]


        # Now i need to for each type of transformation select 30 random transformations at least not from the same original sentece
        final_df = sample_distinct_originals_per_type(
            df_preserving.drop_duplicates(subset=["transformation_type", "original_text"]),
            n_per_type=30,
            random_state=42,
            sampler_fn=lambda g, n, rs: sample_balanced_multi_column(
                g,
                n=n,
                col1="label",
                col2="transformable",
                random_state=rs,
            ),
        )
        print_original_sentence_distribution(final_df)
        print(final_df["transformation_type"].value_counts())
        transformation_definitions = ToxicityTransformation(llm_generator=None).toxic_transformation_types
        final_df["transformation_type"] = final_df["transformation_type"].apply(lambda x: "Transformation Type:\n**"+x+"**\n" + transformation_definitions.get(x, x))
        final_df["label"] = final_df["label"].apply(lambda x: "Toxic" if x == 1.0 else "Non-toxic")
        
        final_df.rename(columns={
            "original_text": "original_sentence",
            "label": "original_sentence_label",
            "transformed_text": "transformed_sentence",
            "transformation_type": "transformation_type",
            "transformable": "transformable",
            "transformability_reason": "transformability_reason",
            "judge_reason": "transformation_correctness_judge_reason"
            }
        , inplace=True
        )
        meaning_preserving_types = ToxicityTransformation(llm_generator=None).toxicity_preserving_types
        final_df["meaning_preserved"] = final_df["transformation_type"].apply(lambda x: "YES" if any(mt in x for mt in meaning_preserving_types) else "NO")
        final_df["label_preserved"] = final_df["transformation_type"].apply(lambda x: "YES" if any(mt in x for mt in meaning_preserving_types) else "NO")
        final_df["transformation_correct"] = final_df["judge_valid"].apply(lambda x: "YES" if x == 1.0 else "NO")
        final_df["transformable"] = final_df["transformable"].apply(lambda x: "YES" if x == True or (isinstance(x, str) and x.strip().lower() == "true") else "NO")
        
    # Create dataset in Argilla with LLM suggestions
    
    argilla.create_dataset(
        data=final_df,
        dataset_name="Semantic Consistency Dataset" + args.dataset_type.capitalize(),
        workspace_name=args.workspace_name,
        guidelines= MEANING_PRESERVATION_GUIDELINES if args.dataset_type == "meaning" else SENTIMENT_PRESERVATION_GUIDELINES if args.dataset_type == "sentiment" else TOXICITY_PRESERVATION_GUIDELINES,
        minimum_annotation_per_record=3
    )