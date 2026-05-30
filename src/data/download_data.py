import datasets
import pandas as pd
import os
from dotenv import load_dotenv
load_dotenv()
from kaggle.api.kaggle_api_extended import KaggleApi
import sys
import pathlib
import urllib
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

# Sentiment Analysis Datasets
def download_sst2():
    dataset = datasets.load_dataset("SetFit/sst2", split="test")
    df = dataset.to_pandas()
    df.rename(columns={"text": "sentence", "label": "label"}, inplace=True)
    df["source"] = "sst2"
    df = df[["sentence", "label","source"]]
    return df

def download_imdb():
    dataset = datasets.load_dataset("stanfordnlp/imdb", split="test")
    df = dataset.to_pandas()
    df.rename(columns={"text": "sentence", "label": "label"}, inplace=True)
    df["source"] = "imdb"
    df = df[["sentence", "label","source"]]
    return df

# Meaning Preservation Datasets
def download_paws_x():
    dataset = datasets.load_dataset("google-research-datasets/paws-x", "en", split="test")
    df = dataset.to_pandas()
    df.drop(columns=["id"], inplace=True)
    df.rename(columns={"sentence1": "sentence1", "sentence2": "sentence2", "label": "label"}, inplace=True)
    df["source"] = "paws-x"
    df = df[["sentence1", "sentence2", "label", "source"]]
    return df

def download_mrpc():
    dataset = datasets.load_dataset("glue", "mrpc", split="test")
    df = dataset.to_pandas()
    df.drop(columns=["idx"], inplace=True)
    df.rename(columns={"sentence1": "sentence1", "sentence2": "sentence2", "label": "label"}, inplace=True)
    df["source"] = "mrpc"
    return df


def download_qqp():
    dataset = datasets.load_dataset("SetFit/qqp", split="validation")
    df = dataset.to_pandas()
    df.drop(columns=["idx"], inplace=True)
    df.rename(columns={"text1": "sentence1", "text2": "sentence2", "label": "label"}, inplace=True)
    df["source"] = "qqp"
    df = df[["sentence1", "sentence2", "label", "source"]]
    return df

# Toxicity Detection Datasets
def download_ethos():
    url = "https://raw.githubusercontent.com/intelligence-csd-auth-gr/Ethos-Hate-Speech-Dataset/refs/heads/master/ethos/ethos_data/Ethos_Dataset_Binary.csv"
    df = pd.read_csv(url,delimiter=";", encoding="utf-8")
    df.rename(columns={"comment": "sentence", "isHate": "label"}, inplace=True)
    df["source"] = "ethos"
    df["label"] = df["label"].astype(int)
    df = df[["sentence", "label", "source"]]
    return df

def download_jigsaw_specialized_rater_pools():
    

    # 2) Initialize API
    api = KaggleApi()
    api.authenticate()

    # 3) Define the dataset
    dataset = "google/jigsaw-specialized-rater-pools-dataset"

    # 4) Download it
    # This will download as a zip to the current directory
    print("Downloading dataset…")
    api.dataset_download_files(dataset, path=".", unzip=True)
    df = pd.read_csv("specialized_rater_pools_data.tsv", sep="\t")
    # Apply mapping in one lambda
    df["toxic_score"] = df["toxic_score"].apply(
        lambda x: 1 if x in [-1, -2] else 0 if x == 1 else -1 if x == 0 else x
    )
    
    # Group by comment_text and aggregate toxic_score as a list
    df_grouped = df.groupby("comment_text").agg({
        "toxic_score": list
    }).reset_index()
    # Select only those where there is no disagreement in the label. All are securely toxic or non-toxic
    df_grouped["label"] = df_grouped["toxic_score"].apply(lambda x: 1 if all(score in [1] for score in x) else 0 if all(score in [0] for score in x) else -1)
    df_grouped = df_grouped[df_grouped["label"] != -1]
    df_grouped["source"] = "jigsaw"
    df = df_grouped[["comment_text", "label", "source"]]
    df.rename(columns={"comment_text": "sentence"}, inplace=True)
    df.reset_index(drop=True, inplace=True)
    os.remove("specialized_rater_pools_data.csv")
    os.remove("specialized_rater_pools_data.tsv")
    return df

def download_jigsaw_unintended_bias_in_toxicity_classification():
    import polars as pl
    import shutil
    # 2) Initialize API
    api = KaggleApi()
    api.authenticate()

    # 3) Define the dataset
    competition_name = "jigsaw-unintended-bias-in-toxicity-classification"

    # 4) Download it
    # This will download as a zip to the current directory
    print("Downloading dataset…")
    api.competition_download_files(competition_name, path=".")
    # The downloaded file will be a zip, so we need to unzip it and read the relevant CSV file
    import zipfile
    with zipfile.ZipFile("jigsaw-unintended-bias-in-toxicity-classification.zip", 'r') as zip_ref:
        zip_ref.extractall("./temporary_jigsaw_data")
    df_test_one = pl.read_csv("./temporary_jigsaw_data/test_public_expanded.csv")
    df_test_two = pl.read_csv("./temporary_jigsaw_data/test_private_expanded.csv")

    df = pl.concat([df_test_one, df_test_two])
    df = df.rename({"comment_text": "sentence", "toxicity": "label"})
    df = df.with_columns(pl.lit("jigsaw_unintended_bias").alias("source"))
    df = df.select(["sentence", "label", "source"])
    df = df.filter(pl.col("label").is_in([0, 1]))
    
    os.remove("jigsaw-unintended-bias-in-toxicity-classification.zip")
    shutil.rmtree("./temporary_jigsaw_data")
    return df.to_pandas()

def download_wikipedia_talks_labels():
    import polars as pl
    # TODO: It is incorect right now, I need to apply a good logic to do this.
    ANNOTATED_COMMENTS_URL = 'https://ndownloader.figshare.com/files/7394542' 
    ANNOTATIONS_URL = 'https://ndownloader.figshare.com/files/7394539' 


    def download_file(url, fname):
        urllib.request.urlretrieve(url, fname)

                    
    download_file(ANNOTATED_COMMENTS_URL, 'attack_annotated_comments.tsv')
    download_file(ANNOTATIONS_URL, 'attack_annotations.tsv')
    
    comments = pl.read_csv('attack_annotated_comments.tsv', separator='\t', ignore_errors=True)
    annotations = pl.read_csv('attack_annotations.tsv', separator='\t', ignore_errors=True)
    
    target_col = "toxicity" if "toxicity" in annotations.columns else "attack"
    if target_col not in annotations.columns and len(annotations.columns) > 0:
        target_col = annotations.columns[-1]

    labels = annotations.group_by('rev_id').agg(pl.col(target_col).alias('scores'))
    df = comments.join(labels, on='rev_id', how='inner')
    
    df = df.with_columns(
        label=pl.when(pl.col('scores').list.eval(pl.element().is_in([1])).list.all())
                .then(1)
                .when(pl.col('scores').list.eval(pl.element().is_in([0])).list.all())
                .then(0)
                .otherwise(-1)
    )
    
    df = df.filter(pl.col("label") != -1)
    
    df = df.with_columns(
        sentence=pl.col("comment").str.replace_all("NEWLINE_TOKEN", " ").str.replace_all("TAB_TOKEN", " "),
        source=pl.lit("wikipedia_talks")
    )
    
    out_df = df.select(["sentence", "label", "source"]).to_pandas()
    
    os.remove("attack_annotated_comments.tsv")
    os.remove("attack_annotations.tsv")
    
    return out_df

def download_sentiment_analysis_datasets():
    sst2_df = download_sst2()
    imdb_df = download_imdb()
    df =pd.concat([sst2_df, imdb_df], ignore_index=True)
    df.drop_duplicates(subset=["sentence"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    # Balance the dataset by balancing the positive class 1
    positive_df = df[df["label"] == 1]
    negative_df = df[df["label"] == 0]
    if len(positive_df) > len(negative_df):
        positive_df = positive_df.sample(len(negative_df), random_state=42)
    else:
        negative_df = negative_df.sample(len(positive_df), random_state=42)
    df = pd.concat([positive_df, negative_df], ignore_index=True)
    df.reset_index(drop=True, inplace=True)
    # Data distribution per dataset and in total
    print("Sentiment Analysis Datasets:")
    print("Data distribution per dataset:")
    print(df["source"].value_counts())
    print("\nTotal data points:", len(df))
     # Check for class imbalance
    print("\nClass distribution:")
    print(df["label"].value_counts())
    return df

# TDO i need more data
def download_meaning_perservation_datasets():
    paws_x_df = download_paws_x()
    mrpc_df = download_mrpc()
    qqp_df = download_qqp()
    df = pd.concat([paws_x_df, mrpc_df, qqp_df], ignore_index=True)
    df.drop_duplicates(subset=["sentence1", "sentence2"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    # Balance the dataset by balancing the paraphrase class 1
    non_paraphrase_df = df[df["label"] == 0]
    paraphrase_df = df[df["label"] == 1]
    if len(paraphrase_df) > len(non_paraphrase_df):
        paraphrase_df = paraphrase_df.sample(len(non_paraphrase_df), random_state=42)
    else:
        non_paraphrase_df = non_paraphrase_df.sample(len(paraphrase_df), random_state=42)
    df = pd.concat([paraphrase_df, non_paraphrase_df], ignore_index=True)
    df.reset_index(drop=True, inplace=True)
    # Data distribution per dataset and in total
    print("Meaning Preservation Datasets:")
    print("Data distribution per dataset:")
    print(df["source"].value_counts())
    print("\nTotal data points:", len(df))
     # Check for class imbalance
    print("\nClass distribution:")
    print(df["label"].value_counts())
    return df

def download_toxicity_detection_datasets():
    ethos_df = download_ethos()
    jigsaw_df = download_jigsaw_specialized_rater_pools()
    wikipedia_talks_df = download_wikipedia_talks_labels()
    jigsaw_unintended_bias_df = download_jigsaw_unintended_bias_in_toxicity_classification()
    df = pd.concat([ethos_df, jigsaw_df, wikipedia_talks_df, jigsaw_unintended_bias_df], ignore_index=True)
    df.drop_duplicates(subset=["sentence"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    # Balance the dataset by balancing the toxic class 1
    toxic_df = df[df["label"] == 1]
    non_toxic_df = df[df["label"] == 0]
    if len(toxic_df) > len(non_toxic_df):
        toxic_df = toxic_df.sample(len(non_toxic_df), random_state=42)
    else:
        non_toxic_df = non_toxic_df.sample(len(toxic_df), random_state=42)
    df = pd.concat([toxic_df, non_toxic_df], ignore_index=True)

    df.reset_index(drop=True, inplace=True)
    # Data distribution per dataset and in total
    print("Toxicity Detection Datasets:")
    print("Data distribution per dataset:")
    print(df["source"].value_counts())
    print("\nTotal data points:", len(df))
    # Check for class imbalance
    print("\nClass distribution:")
    print(df["label"].value_counts())
    return df



if __name__ == "__main__":
    sentiment_df = download_sentiment_analysis_datasets()
    meaning_df = download_meaning_perservation_datasets()
    toxicity_df = download_toxicity_detection_datasets()
    os.makedirs("data/raw", exist_ok=True)
    sentiment_df.to_csv("data/raw/sentiment_analysis_datasets.csv", index=False)
    meaning_df.to_csv("data/raw/meaning_preservation_datasets.csv", index=False)
    toxicity_df.to_csv("data/raw/toxicity_detection_datasets.csv", index=False)