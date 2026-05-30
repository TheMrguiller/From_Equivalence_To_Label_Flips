from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np
import torch
from tqdm import tqdm

class MeaningPreservationTransformer:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = None): # sentence-transformers/LaBSE
        """Initialize SentenceTransformer model."""
        self.model = SentenceTransformer(model_name, device=device,trust_remote_code=True)
        self.model.eval()  # Set the model to evaluation mode
        self.model_name = model_name

    def embed(self, texts: List[str]) -> List[float]:
        """Encode a single text into a vector."""
        if self.model_name == "jinaai/jina-embeddings-v5-text-small":
            # Special handling for this model if needed
            embedding = self.model.encode(texts, normalize_embeddings=False, show_progress_bar=True,task="text-matching")

        else:
            embedding = self.model.encode(texts, normalize_embeddings=False, show_progress_bar=True)

        # Convert PyTorch tensor to numpy if needed
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.cpu().numpy()
        
        # Convert to list if it's numpy array
        if isinstance(embedding, np.ndarray):
            return embedding.tolist()
        
        # Otherwise, assume it's already a list
        return embedding
    def predict(self, text1: str, text2: str) -> List[float]:
        
        texts = [text1, text2]
        embeddings = self.embed(texts)
        # Cosine similarity between the two embeddings
        embedding1, embedding2 = embeddings
        cosine_similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
        return cosine_similarity
        
    def predict_batch(self, texts1: List[str], texts2: List[str],batch_size: int = 64) -> np.ndarray:
        """Encode a batch of texts into vectors."""
        embeddings1 = self.embed(texts1)
        embeddings2 = self.embed(texts2)
        # Cosine similarity between the two sets of embeddings matrix multiplication

        embeddings1 = np.array(embeddings1)
        embeddings2 = np.array(embeddings2)
        cosine_similarities = np.dot(embeddings1, embeddings2.T) / (np.linalg.norm(embeddings1, axis=1)[:, np.newaxis] * np.linalg.norm(embeddings2, axis=1)[np.newaxis, :])
        # Get only the diagonal elements which correspond to the similarity between corresponding pairs
        return np.diag(cosine_similarities)
    
import evaluate

class BLEUScorer:
    """
    Computes BLEU (Bilingual Evaluation Understudy) score.
    
    BLEU is a metric for evaluating a generated sentence to a reference sentence. 
    It computes the geometric mean of the n-gram precision scores (usually up to 4-grams) 
    multiplied by a brevity penalty to prevent very short candidates from receiving too high a score.
    It ranges from 0 to 1.
    """
    def __init__(self):
        self.bleu = evaluate.load("bleu")

    def predict(self, reference: list | str, hypothesis: str) -> float:
        """Computes the score for a single pair."""
        if isinstance(reference, str):
            reference = [reference]
        return self.predict_batch([reference], [hypothesis])[0]
    
    def predict_batch(self, references: List[List[str]], hypotheses: List[str],batch_size: int = 64) -> List[float]:
            """
            Computes the BLEU score.

            Args:
                references (List[List[str]]): The references.
                hypotheses (List[str]): The predictions.

            Returns:
                List[float]: The BLEU score.
            """
            assert len(references) == len(hypotheses), "Input lists must be the same length."
            scores = []
            for i in tqdm(range(len(references)), desc="Computing BLEU scores",total=len(references)):
                # Handle empty strings to avoid division by zero
                if not references[i] or not hypotheses[i] or not references[i][0].strip() or not hypotheses[i].strip():
                    scores.append(0.0)  # Return 0 for empty strings
                else:
                    try:
                        results = self.bleu.compute(predictions=[hypotheses[i]], references=[references[i]])
                        scores.append(results['bleu'])  # BLEU score
                    except ZeroDivisionError:
                        # Handle edge cases where BLEU computation fails
                        scores.append(0.0)
            return scores

import transformers.pytorch_utils
# Mock the removed 'find_pruneable_heads_and_indices' which bleurt_pytorch tries to import
if not hasattr(transformers.pytorch_utils, 'find_pruneable_heads_and_indices'):
    transformers.pytorch_utils.find_pruneable_heads_and_indices = lambda *args, **kwargs: (None, None)

# Fix missing module for BertTokenizerFast
import sys
from transformers.models.bert import tokenization_bert
# sys.modules['transformers.models.bert.tokenization_bert_fast'] = tokenization_bert

# Inject get_head_mask and _convert_head_mask_to_5d missing from transformers >5.0
import transformers.modeling_utils
def _convert_head_mask_to_5d(self, head_mask, num_hidden_layers):
    if head_mask.dim() == 1:
        head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
    elif head_mask.dim() == 2:
        head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
    assert head_mask.dim() == 5, f"head_mask.dim != 5, instead {head_mask.dim()}"
    head_mask = head_mask.to(dtype=self.dtype)
    return head_mask

def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
    if head_mask is not None:
        head_mask = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
        if is_attention_chunked is True:
            head_mask = head_mask.unsqueeze(-1)
    else:
        head_mask = [None] * num_hidden_layers
    return head_mask

from bleurt_pytorch import BleurtConfig, BleurtForSequenceClassification, BleurtTokenizer
from bleurt_pytorch.bleurt.modeling_bleurt import BleurtPreTrainedModel

BleurtPreTrainedModel._convert_head_mask_to_5d = _convert_head_mask_to_5d
BleurtPreTrainedModel.get_head_mask = get_head_mask

class BLEURTScorer:
    """
    Computes BLEURT (Bilingual Evaluation Understudy with Representations from Transformers) score.
    
    BLEURT is a learned evaluation metric based on BERT. It is trained to model human judgments 
    of translation quality. It takes a pair of sentences (reference and candidate) and returns 
    a score that correlates with human ratings.
    """
    def __init__(self, model_name: str = "bleurt-base-128"):
        config = BleurtConfig.from_pretrained('lucadiliello/BLEURT-20')
        self.model = BleurtForSequenceClassification.from_pretrained('lucadiliello/BLEURT-20')
        self.tokenizer = BleurtTokenizer.from_pretrained('lucadiliello/BLEURT-20')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def predict(self, reference: str, hypothesis: str) -> float:
        """Computes the score for a single pair."""
        return self.predict_batch([reference], [hypothesis])[0]
    
    def predict_batch(self, references: List[str], hypotheses: List[str], batch_size: int = 8) -> List[float]:
            """
            Computes the BLEURT score in a memory-efficient way by moving tensors to CPU after use.
            """
            assert len(references) == len(hypotheses), "Input lists must be the same length."
            scores = []
            
            
            for i in tqdm(range(0, len(references), batch_size),
                        desc="Computing Bleurt scores",
                        total=(len(references) + batch_size - 1) // batch_size):
                with torch.no_grad():
                    # Slice the batch
                    refs_batch = references[i:i + batch_size]
                    hyps_batch = hypotheses[i:i + batch_size]
                    
                    # Tokenize and move to the model device
                    inputs = self.tokenizer(
                        refs_batch, hyps_batch,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors='pt'
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    # Forward pass
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        batch_scores = outputs.logits.view(-1).cpu().numpy()
                        # BLEURT scores are unbounded logits roughly between [-1.5, 1.5]
                        # We min-max normalize them to roughly [0, 1] range to match standard semantics
                        # Using empirical bounds often seen in BLEURT-20
                        batch_scores = (batch_scores + 1.5) / 3.0
                        batch_scores = np.clip(batch_scores, 0.0, 1.0).tolist()
                    
                    scores.extend(batch_scores)
                    
                    # Explicitly move inputs to CPU and free cache
                    del inputs
                    torch.cuda.empty_cache()
            
            return scores

class ROUGEScorer:
    """
    Computes ROUGE (Recall-Oriented Understudy for Gisting Evaluation) score.
    
    ROUGE measures the overlap of N-grams between the system output and the reference summary. 
    ROUGE-L (used here) is based on the Longest Common Subsequence (LCS) statistics. 
    It focuses on recall, making it popular for summarization tasks.
    """
    def __init__(self):
        self.rouge = evaluate.load('rouge')

    def predict(self, reference: str, hypothesis: str) -> float:
        """Computes the score for a single pair."""
        return self.predict_batch([reference], [hypothesis])[0]
    
    def predict_batch(self, references: List[str], hypotheses: List[str], batch_size: int = 64) -> List[float]:
            """
            Computes the ROUGE score.

            Args:
                references (List[str]): The references.
                hypotheses (List[str]): The predictions.

            Returns:
                List[float]: The ROUGE-L score.
            """
            assert len(references) == len(hypotheses), "Input lists must be the same length."
            scores = []
            for i in tqdm(range(len(references)), desc="Computing ROUGE scores", total=len(references)):
                results = self.rouge.compute(predictions=[hypotheses[i]], references=[references[i]])
                scores.append(results['rougeL'])  # ROUGE-L scores
            return scores

class BERTScoreScorer:
    
    """
    Computes BERTScore.
    
    BERTScore leverages the pre-trained contextual embeddings from BERT and matches words in 
    candidate and reference sentences by cosine similarity. It computes precision, recall, 
    and F1 measure, which have been shown to correlate well with human judgment.
    """
    def __init__(self, model_name: str = "bert-base-uncased", device: str = None):
        self.bertscore = evaluate.load("bertscore")
        self.device = device

    def predict(self, reference: str, hypothesis: str) -> float:
        """Computes the score for a single pair."""
        return self.predict_batch([reference], [hypothesis])[0]
    
    def predict_batch(self, references: List[str], hypotheses: List[str], batch_size: int = 32) -> List[float]:
            """
            Computes the BERTScore.

            Args:
                references (List[str]): The references.
                hypotheses (List[str]): The predictions.

            Returns:
                List[float]: The BERTScore F1.
            """
            assert len(references) == len(hypotheses), "Input lists must be the same length."
            scores = []
            for i in tqdm(range(0, len(references), batch_size), desc="Computing BERTScore scores", total=(len(references) + batch_size - 1) // batch_size):
                ref_batch = references[i:i+batch_size]
                hyp_batch = hypotheses[i:i+batch_size]
                results = self.bertscore.compute(predictions=hyp_batch, references=ref_batch, lang="en", device=self.device)
                scores.extend(results['f1'])
            return scores

class METEORScorer:
    """
    Computes METEOR (Metric for Evaluation of Translation with Explicit ORdering) score.
    
    METEOR is based on the harmonic mean of unigram precision and recall, with recall weighted 
    higher than precision. It also has features for exact word matching, stemming, and synonym 
    matching, along with a fragmentation penalty to address word ordering.
    """
    def __init__(self):
        self.meteor = evaluate.load("meteor")

    def predict(self, reference: list | str, hypothesis: str) -> float:
        """Computes the score for a single pair."""
        if isinstance(reference, str):
            reference = [reference]
        return self.predict_batch([reference], [hypothesis])[0]
    
    def predict_batch(self, references: List[List[str]], hypotheses: List[str], batch_size: int = 64) -> List[float]:
            """
            Computes the METEOR score.

            Args:
                references (List[List[str]]): The references.
                hypotheses (List[str]): The predictions.

            Returns:
                List[float]: The METEOR score.
            """
            assert len(references) == len(hypotheses), "Input lists must be the same length."
            scores = []
            for i in tqdm(range(len(references)), desc="Computing METEOR scores", total=len(references)):
                
                results = self.meteor.compute(predictions=[hypotheses[i]], references=[references[i]])
                scores.append(results['meteor'])  # METEOR scores
            return scores

class CHRFScorer:
    """
    Computes chrF (Character n-gram F-score).
    
    chrF measures the F-score of character n-grams (usually up to 6-grams). 
    It is particularly effective for morphologically rich languages where word-level metrics 
    might fail due to inflections.
    """
    def __init__(self):
        self.chrf = evaluate.load("chrf")

    def predict(self, reference: str, hypothesis: str) -> float:
        """Computes the score for a single pair."""
        return self.predict_batch([reference], [hypothesis])[0]
    
    def predict_batch(self, references: List[str], hypotheses: List[str], batch_size: int = 64) -> List[float]:
            """
            Computes the CHRF score.

            Args:
                references (List[str]): The references.
                hypotheses (List[str]): The predictions.

            Returns:
                List[float]: The CHRF score.
            """
            assert len(references) == len(hypotheses), "Input lists must be the same length."
            scores = []
            for i in tqdm(range(len(references)), desc="Computing CHRF scores", total=len(references)):
                results = self.chrf.compute(predictions=[hypotheses[i]], references=[references[i]], word_order=2, lowercase=True)
                score = results['score']  # CHRF score
                scores.append(score/100.0)
            return scores
    

if __name__ == "__main__":
     
    
    text1 = "The cat is on the mat."
    text2 = "A cat is sitting on a mat."
    model_names = ["google/embeddinggemma-300m",
    "Qwen/Qwen3-Embedding-0.6B",
    "sentence-transformers/all-MiniLM-L6-v2",
    "jinaai/jina-embeddings-v5-text-small",
    "infgrad/Jasper-Token-Compression-600M"]
    for model_name in model_names:
        print(f"Evaluating meaning preservation using {model_name}...")
        mp_transformer = MeaningPreservationTransformer(model_name=model_name)
        similarity_score = mp_transformer.predict(text1, text2)
        print(f"Cosine similarity between the two texts using {model_name}: {similarity_score:.4f}")
    del mp_transformer
    other_metrics = [BLEUScorer(), BLEURTScorer(), ROUGEScorer(), BERTScoreScorer(), METEORScorer(), CHRFScorer()]
    for metric in other_metrics:
        print(f"Evaluating meaning preservation using {metric.__class__.__name__}...")
        score = metric.predict(text1, text2)
        print(f"{metric.__class__.__name__} score between the two texts: {score:.4f}")


