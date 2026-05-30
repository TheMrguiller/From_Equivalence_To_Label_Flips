#!/bin/bash

source .venv/bin/activate


# # Meaning preservation
# input_file=(
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_bert_score_base.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_bleu_base.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_bleurt_base.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_chrf_base.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_meteor_base.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_rouge_base.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_transformer_google_embeddinggemma-300m.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_transformer_infgrad_Jasper-Token-Compression-600M.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_transformer_jinaai_jina-embeddings-v5-text-small.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_transformer_Qwen_Qwen3-Embedding-0.6B.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_transformer_sentence-transformers_all-MiniLM-L6-v2.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_llm_granite-4.0-h-tiny.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_llm_granite-4.0-h-small.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_llm_Qwen2.5-7B-Instruct.csv"
# "data/transformed_pred/meaning_preservation/meaning_preservation_predictions_llm_Qwen2.5-32B-Instruct.csv"
# )
# base_input_file=(
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_bert_score_base.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_bleu_base.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_bleurt_base.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_chrf_base.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_meteor_base.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_rouge_base.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_transformer_google_embeddinggemma-300m.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_transformer_infgrad_Jasper-Token-Compression-600M.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_transformer_jinaai_jina-embeddings-v5-text-small.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_transformer_Qwen_Qwen3-Embedding-0.6B.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_transformer_sentence-transformers_all-MiniLM-L6-v2.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_llm_granite-4.0-h-tiny.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_llm_granite-4.0-h-small.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_llm_Qwen2.5-7B-Instruct.csv"
# "data/base_pred/meaning_preservation/meaning_preservation_predictions_llm_Qwen2.5-32B-Instruct.csv"
# )
# output_file=(
# "data/results/meaning_preservation/meaning_preservation_predictions_bert_score_base.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_bleu_base.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_bleurt_base.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_chrf_base.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_meteor_base.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_rouge_base.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_transformer_google_embeddinggemma-300m.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_transformer_infgrad_Jasper-Token-Compression-600M.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_transformer_jinaai_jina-embeddings-v5-text-small.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_transformer_Qwen_Qwen3-Embedding-0.6B.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_transformer_sentence-transformers_all-MiniLM-L6-v2.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_llm_granite-4.0-h-tiny.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_llm_granite-4.0-h-small.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_llm_Qwen2.5-7B-Instruct.json"
# "data/results/meaning_preservation/meaning_preservation_predictions_llm_Qwen2.5-32B-Instruct.json"
# )

# for i in "${!input_file[@]}"; do
#     python3 src/scripts/eval_predictions/analyse_result.py \
#         --input-file "${input_file[$i]}" \
#         --base_input_file "${base_input_file[$i]}" \
#         --output-file "${output_file[$i]}" \
#         --task-type "meaning_preservation" \
#         --output_type "continuous"
# done

# Toxicity

input_file=(
"data/transformed_pred/toxicity/toxicity_predictions_detoxify_original.csv"
"data/transformed_pred/toxicity/toxicity_predictions_transformer_s-nlp_roberta_toxicity_classifier.csv"
"data/transformed_pred/toxicity/toxicity_predictions_transformer_textdetox_xlmr-large-toxicity-classifier-v2.csv"
"data/transformed_pred/toxicity/toxicity_predictions_transformer_tomh_toxigen_roberta.csv"
"data/transformed_pred/toxicity/toxicity_predictions_transformer_Xuhui_ToxDect-roberta-large.csv"
"data/transformed_pred/toxicity/toxicity_predictions_llm_granite-4.0-h-tiny.csv"
"data/transformed_pred/toxicity/toxicity_predictions_llm_granite-4.0-h-small.csv"
"data/transformed_pred/toxicity/toxicity_predictions_llm_Qwen2.5-7B-Instruct.csv"
"data/transformed_pred/toxicity/toxicity_predictions_llm_Qwen2.5-32B-Instruct.csv"
)
base_input_file=(
"data/base_pred/toxicity/toxicity_predictions_detoxify_original.csv"
"data/base_pred/toxicity/toxicity_predictions_transformer_s-nlp_roberta_toxicity_classifier.csv"
"data/base_pred/toxicity/toxicity_predictions_transformer_textdetox_xlmr-large-toxicity-classifier-v2.csv"
"data/base_pred/toxicity/toxicity_predictions_transformer_tomh_toxigen_roberta.csv"
"data/base_pred/toxicity/toxicity_predictions_transformer_Xuhui_ToxDect-roberta-large.csv"
"data/base_pred/toxicity/toxicity_predictions_llm_granite-4.0-h-tiny.csv"
"data/base_pred/toxicity/toxicity_predictions_llm_granite-4.0-h-small.csv"
"data/base_pred/toxicity/toxicity_predictions_llm_Qwen2.5-7B-Instruct.csv"
"data/base_pred/toxicity/toxicity_predictions_llm_Qwen2.5-32B-Instruct.csv"
)
output_file=(
"data/results/toxicity/toxicity_predictions_detoxify_original.json"
"data/results/toxicity/toxicity_predictions_transformer_s-nlp_roberta_toxicity_classifier.json"
"data/results/toxicity/toxicity_predictions_transformer_textdetox_xlmr-large-toxicity-classifier-v2.json"
"data/results/toxicity/toxicity_predictions_transformer_tomh_toxigen_roberta.json"
"data/results/toxicity/toxicity_predictions_transformer_Xuhui_ToxDect-roberta-large.json"
"data/results/toxicity/toxicity_predictions_llm_granite-4.0-h-tiny.json"
"data/results/toxicity/toxicity_predictions_llm_granite-4.0-h-small.json"
"data/results/toxicity/toxicity_predictions_llm_Qwen2.5-7B-Instruct.json"
"data/results/toxicity/toxicity_predictions_llm_Qwen2.5-32B-Instruct.json"
)

for i in "${!input_file[@]}"; do
    python3 src/scripts/eval_predictions/analyse_result.py \
        --input-file "${input_file[$i]}" \
        --base_input_file "${base_input_file[$i]}" \
        --output-file "${output_file[$i]}" \
        --task-type "toxicity" \
        --output_type "binary"
done

# # Sentiment

# input_file=(
# "data/transformed_pred/sentiment/sentiment_predictions_transformer_cardiffnlp_twitter-roberta-base-sentiment-latest.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_transformer_distilbert_distilbert-base-uncased-finetuned-sst-2-english.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_transformer_finiteautomata_bertweet-base-sentiment-analysis.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_transformer_siebert_sentiment-roberta-large-english.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_transformer_yangheng_deberta-v3-large-absa-v1.1.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_llm_granite-4.0-h-tiny.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_llm_granite-4.0-h-small.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_llm_Qwen2.5-7B-Instruct.csv"
# "data/transformed_pred/sentiment/sentiment_predictions_llm_Qwen2.5-32B-Instruct.csv"
# )
# base_input_file=(
# "data/base_pred/sentiment/sentiment_predictions_transformer_cardiffnlp_twitter-roberta-base-sentiment-latest.csv"
# "data/base_pred/sentiment/sentiment_predictions_transformer_distilbert_distilbert-base-uncased-finetuned-sst-2-english.csv"
# "data/base_pred/sentiment/sentiment_predictions_transformer_finiteautomata_bertweet-base-sentiment-analysis.csv"
# "data/base_pred/sentiment/sentiment_predictions_transformer_siebert_sentiment-roberta-large-english.csv"
# "data/base_pred/sentiment/sentiment_predictions_transformer_yangheng_deberta-v3-large-absa-v1.1.csv"
# "data/base_pred/sentiment/sentiment_predictions_llm_granite-4.0-h-tiny.csv"
# "data/base_pred/sentiment/sentiment_predictions_llm_granite-4.0-h-small.csv"
# "data/base_pred/sentiment/sentiment_predictions_llm_Qwen2.5-7B-Instruct.csv"
# "data/base_pred/sentiment/sentiment_predictions_llm_Qwen2.5-32B-Instruct.csv"
# )
# output_file=(
# "data/results/sentiment/sentiment_predictions_transformer_cardiffnlp_twitter-roberta-base-sentiment-latest.json"
# "data/results/sentiment/sentiment_predictions_transformer_distilbert_distilbert-base-uncased-finetuned-sst-2-english.json"
# "data/results/sentiment/sentiment_predictions_transformer_finiteautomata_bertweet-base-sentiment-analysis.json"
# "data/results/sentiment/sentiment_predictions_transformer_siebert_sentiment-roberta-large-english.json"
# "data/results/sentiment/sentiment_predictions_transformer_yangheng_deberta-v3-large-absa-v1.1.json"
# "data/results/sentiment/sentiment_predictions_llm_granite-4.0-h-tiny.json"
# "data/results/sentiment/sentiment_predictions_llm_granite-4.0-h-small.json"
# "data/results/sentiment/sentiment_predictions_llm_Qwen2.5-7B-Instruct.json"
# "data/results/sentiment/sentiment_predictions_llm_Qwen2.5-32B-Instruct.json"
# )

# for i in "${!input_file[@]}"; do
#     python3 src/scripts/eval_predictions/analyse_result.py \
#         --input-file "${input_file[$i]}" \
#         --base_input_file "${base_input_file[$i]}" \
#         --output-file "${output_file[$i]}" \
#         --task-type "sentiment" \
#         --output_type "binary"
# done