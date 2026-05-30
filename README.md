# Semantic Consistency Evaluation in NLP Models

> **Paper Title**: From Equivalence to Label Flips: A Study of Semantic Consistency in Language Models Using Controlled Linguistic Transformations
>
> **Authors**: Guillermo Villate-Castillo, Marco Shappeck, Borja Sanz Urquijo, Javier Del Ser
>
> **Venue**: CLiC-it, 2026

## Abstract

Despite strong benchmark performance, large language models (LLMs) often produce unstable predictions under semantically equivalent input variations, raising concerns about their reliability. Existing evaluation frameworks identify failure cases through targeted perturbations, but they do not explicitly measure semantic consistency: the stability of model predictions under meaning-preserving transformations. In this work, we propose a framework for evaluating semantic consistency alongside controlled counterfactual transformation transformations that assess appropriate sensitivity to semantic changes. Our approach leverages LLMs to generate diverse input variations, including paraphrases, near-boundary examples, and label-altering transformations, and incorporates a semantic verification stage to identify and filter cases where valid transformations cannot be constructed under a given transformation type. We evaluate pretrained encoders (Pretrained Language Models, PLMs) and decoder-only LLMs across multiple Natural Language Processing (NLP) tasks, including paraphrase identification, sentiment analysis, and toxicity detection. Our results indicate that high benchmark accuracy does not necessarily imply robust semantic behaviour. Under controlled meaning-preserving transformations, encoder-based models frequently alter their predictions, revealing a reliance on shallow lexical correlations. Decoder-only LLMs, however, exhibit greater invariance across semantically equivalent inputs, suggesting more stable semantic representations. These findings highlight the limited robustness of current evaluation practices, calling for a massive adoption of protocols that explicitly account for the semantic robustness of performance metrics under controlled counterfactual transformations.

---

## Method Overview

<!-- Add your method figure here -->
[Method Overview](assets/diagram_framework.png)

<!-- Uncomment and update the path above once you add your figure to the repository -->

---

## Table of Contents

- [Installation](#installation)
- [Data](#data)
- [Reproducing Results](#reproducing-results)
- [Project Structure](#project-structure)
- [Citation](#citation)

---

## Installation

### Requirements

- Python 3.10+
- CUDA (optional, for GPU acceleration)

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_REPO/Semantic_Consistency.git
cd Semantic_Consistency

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.template .env
# Edit .env with your API keys (see Configuration section)
```

### Configuration

Create a `.env` file with the following variables:

| Variable | Description | Required |
|----------|-------------|----------|
| `API_KEY` | OpenAI or compatible LLM API key | For LLM experiments |
| `API_URL` | API endpoint URL | For LLM experiments |
| `HF_TOKEN` | Hugging Face token | For data download |
| `HF_USERNAME` | Hugging Face username | For data download |

---

## Data

### Download Pre-processed Data (Recommended)

All datasets used in our experiments are publicly available on Hugging Face:

```bash
python src/data/download_processed_data.py --hf_username TheMrguiller
```

This downloads:
- **Annotations**: Human judgments from expert annotators
- **Judge Transformability**: LLM-based transformation quality assessments  
- **Base Predictions**: Model predictions on original data
- **Transformed Predictions**: Model predictions on transformed data

### Datasets Used

| Task | Dataset | Source |
|------|---------|--------|
| Sentiment Analysis | SST-2 | [Stanford NLP](https://nlp.stanford.edu/sentiment/) |
| Sentiment Analysis | IMDB | [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/) |
| Toxicity Detection | ETHOS | [Intelligence-csd-auth-gr](https://github.com/intelligence-csd-auth-gr/Ethos-Hate-Speech-Dataset) |
| Toxicity Detection | Jigsaw | [Kaggle](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) |
| Meaning Preservation | PAWS-X | [Google Research](https://github.com/google-research-datasets/paws) |
| Meaning Preservation | MRPC | [Microsoft](https://www.microsoft.com/en-us/download/details.aspx?id=52398) |
| Meaning Preservation | QQP | [Quora](https://www.quora.com/q/quoradata/First-Quora-Dataset-Release-Question-Pairs) |

---

## Reproducing Results

### Option 1: Using Pre-processed Data (Fastest)

```bash
# 1. Download processed data
python src/data/download_processed_data.py --hf_username TheMrguiller

# 2. Run analysis
python src/scripts/eval_predictions/analyse_result.py --task-type sentiment
python src/scripts/eval_predictions/analyse_result.py --task-type toxicity
python src/scripts/eval_predictions/analyse_result.py --task-type meaning_preservation
```

### Option 2: Full Pipeline (From Scratch)

#### Step 1: Download Raw Data

```bash
python src/data/download_data.py
```

#### Step 2: Apply Transformations

```bash
# Sentiment transformations
python src/scripts/data_transformations/sentiment_data_transformation.py \
    --api_key $API_KEY --api_url $API_URL --model_name your-model

# Toxicity transformations
python src/scripts/data_transformations/toxic_data_transformation.py \
    --api_key $API_KEY --api_url $API_URL --model_name your-model

# Meaning preservation transformations
python src/scripts/data_transformations/meaning_data_transformation.py \
    --api_key $API_KEY --api_url $API_URL --model_name your-model
```

#### Step 3: Run Base Predictions

```bash
# Transformer-based models
python src/scripts/base_predictions/sentiment_pred.py --model_type transformer
python src/scripts/base_predictions/toxicity_pred.py --model_type transformer
python src/scripts/base_predictions/meaning_pred.py --model_type transformer

# LLM-based models (requires API access)
python src/scripts/base_predictions/sentiment_pred.py --model_type llm \
    --api_key $API_KEY --api_url $API_URL --model_name_or_path your-model
```

#### Step 4: Run Transformed Predictions

```bash
python src/scripts/transform_pred/sentiment_pred.py --model_type transformer
python src/scripts/transform_pred/toxicity_pred.py --model_type transformer
python src/scripts/transform_pred/meaning_pred.py --model_type transformer
```

#### Step 5: Evaluate Results

```bash
python src/scripts/eval_predictions/analyse_result.py --task-type sentiment
python src/scripts/eval_predictions/analyse_result.py --task-type toxicity
python src/scripts/eval_predictions/analyse_result.py --task-type meaning_preservation
```

---

## Project Structure

```
├── data/
│   ├── annotations/              # Human annotations
│   ├── base_pred/                # Predictions on original data
│   ├── transformed_pred/         # Predictions on transformed data
│   ├── judge_transformability/   # Transformation quality judgments
│   ├── processed/                # Intermediate data
│   └── raw/                      # Raw downloaded datasets
│
├── src/
│   ├── data/                     # Data download/upload scripts
│   ├── transformations/          # Text transformation implementations
│   ├── scripts/                  # Experiment scripts
│   │   ├── base_predictions/
│   │   ├── transform_pred/
│   │   ├── data_transformations/
│   │   └── eval_predictions/
│   ├── sentiment_analysis/       # Sentiment models
│   ├── toxicity_analysis/        # Toxicity models
│   └── meaning_perservation_analysys/  # Meaning preservation models
│
├── requirements.txt
└── README.md
```

---

## Citation

If you use this code or data in your research, please cite our paper:

```bibtex
@inproceedings{villate2026semantic,
  title={From Equivalence to Label Flips: A Study of Semantic Consistency in Language Models Using Controlled Linguistic Transformations},
  author={Villate-Castillo, Guillermo and Shappeck, Marco and Sanz Urquijo, Borja and Del Ser, Javier},
  booktitle={Proceedings of the 10th Italian Conference on Computational Linguistics (CLiC-it)},
  year={2026}
}
```

<!-- Uncomment and update when DOI is available -->
<!-- **DOI**: [10.xxxx/xxxxx](https://doi.org/10.xxxx/xxxxx) -->

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

