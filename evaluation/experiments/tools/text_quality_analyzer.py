# Copyright 2024 THU-BPM MarkLLM.
# SPDX-License-Identifier: Apache-2.0
# Modified for TRACER.

import math
import torch
import sacrebleu
from typing import Any, Dict, List, Optional
try:
    from bert_score import BERTScorer
except ImportError:
    BERTScorer = None
from rouge_score import rouge_scorer


class TextQualityAnalyzer:
    """Base class for text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str):
        pass


def _reference_list(reference) -> List[str]:
    if isinstance(reference, str):
        return [reference]
    if isinstance(reference, (list, tuple)):
        return [str(item) for item in reference if str(item).strip()]
    return [str(reference)]


class DirectTextQualityAnalyzer(TextQualityAnalyzer):
    """Base class for direct text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str):
        pass


class ReferencedTextQualityAnalyzer(TextQualityAnalyzer):
    """Base class for referenced text quality analyzer."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference):
        pass


class PPLCalculator(DirectTextQualityAnalyzer):
    """Perplexity calculator for text quality analysis."""

    def __init__(self, model, tokenizer, device='cuda') -> None:
        """
            Initialize the perplexity calculator.

            Parameters:
                model: The language model for perplexity calculation.
                tokenizer: The tokenizer for the language model.
                device (str): The device to use for the calculation.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def analyze(self, text: str):
        """Calculate the perplexity of the given text."""
        criterion = torch.nn.CrossEntropyLoss()
        encoded_text = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.device)
        logits = self.model(torch.unsqueeze(encoded_text, 0), return_dict=True).logits[0]
        loss = criterion(logits[:-1], encoded_text[1:])
        ppl = torch.exp(loss)
        return ppl.item()


class LogDiversityAnalyzer(DirectTextQualityAnalyzer):
    """Log diversity analyzer for text quality analysis."""
    
    def __init__(self) -> None:
        super().__init__()

    def _eval_text(self, text: str, ngram: int):
        """Evaluate text to compute the number of unique and total n-grams."""
        tokens = text.split()
        ngram_set = set()
        total_ngrams = 0

        for i in range(len(tokens) - ngram + 1):
            ngram_set.add(" ".join(tokens[i:i + ngram]))
            total_ngrams += 1

        return len(ngram_set), total_ngrams

    def _eval_one_instance(self, text: str, ngram_list: list):
        """Evaluate a single text instance for multiple n-gram lengths."""
        results = {}
        for n in ngram_list:
            unique, total = self._eval_text(text, n)
            results[n] = {"unique": unique, "total": total}
        unique_tokens = set(text.split())
        return results, unique_tokens

    def analyze(self, text: str):
        """Analyze text to compute log diversity based on n-gram uniqueness."""
        ngram_list = [2, 3, 4]
        prediction_results = {n: {"unique": 0, "total": 0} for n in ngram_list}
        unique_token_set = set()

        stripped_text = text.strip()
        ngram_results, unique_tokens = self._eval_one_instance(stripped_text, ngram_list)

        unique_token_set.update(unique_tokens)

        for n in ngram_list:
            prediction_results[n]["unique"] += ngram_results[n]["unique"]
            prediction_results[n]["total"] += ngram_results[n]["total"]

        # Compute diversity scores for each n-gram length
        diversity_scores = [
            1 - (prediction_results[n]["unique"] / prediction_results[n]["total"])
            for n in ngram_list
        ]

        # Overall diversity is the product of individual n-gram diversities
        overall_diversity = (1 - diversity_scores[0] / 100) * (1 - diversity_scores[1] / 100) * (1 - diversity_scores[2] / 100)
        log_diversity = -math.log(max(1 - overall_diversity, math.exp(-20)))

        return log_diversity


class BLEUCalculator(ReferencedTextQualityAnalyzer):
    """BLEU calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the BLEU score of the given text with the reference."""
        references = _reference_list(reference)
        b = sacrebleu.corpus_bleu([text], [[ref] for ref in references]).score
        return b


class ROUGE1Calculator(ReferencedTextQualityAnalyzer):
    """ROUGE1 calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the ROUGE-1 score of the given text with the reference."""
        scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
        return max(
            scorer.score(text, ref)['rouge1'].fmeasure
            for ref in _reference_list(reference)
        )


class ROUGE2Calculator(ReferencedTextQualityAnalyzer):
    """ROUGE2 calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the ROUGE-2 score of the given text with the reference."""
        scorer = rouge_scorer.RougeScorer(['rouge2'], use_stemmer=True)
        return max(
            scorer.score(text, ref)['rouge2'].fmeasure
            for ref in _reference_list(reference)
        )


class ROUGELCalculator(ReferencedTextQualityAnalyzer):
    """ROUGEL calculator for text quality analysis."""

    def __init__(self) -> None:
        pass

    def analyze(self, text: str, reference: str):
        """Calculate the ROUGE-L score of the given text with the reference."""
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        return max(
            scorer.score(text, ref)['rougeL'].fmeasure
            for ref in _reference_list(reference)
        )
    

class BERTScoreCalculator(ReferencedTextQualityAnalyzer):
    """BERTScore calculator for text quality analysis."""

    def __init__(self, model_path: str) -> None:
        if BERTScorer is None:
            raise ImportError(
                "BERTScoreCalculator requires `bert_score`. "
                "Please install it with: pip install bert-score"
            )
        self.model_path = model_path
        self.bert_scorer = BERTScorer(
            model_type=model_path,
            num_layers=8,
            batch_size=32,
            nthreads=4,
            all_layers=False,
            idf=False,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            rescale_with_baseline=False,
            lang="en"
        )
    
    def analyze(self, text: str, reference: str):
        """Calculate the BERTScore of the given text with the reference."""
        references = _reference_list(reference)
        P, R, F1 = self.bert_scorer.score([text] * len(references), references)
        return max(F1.tolist())
