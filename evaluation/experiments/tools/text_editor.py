# Copyright 2024 THU-BPM MarkLLM.
# SPDX-License-Identifier: Apache-2.0
# Modified for TRACER.

import os
import random
import re

import nltk
from nltk.corpus import wordnet
from transformers import AutoTokenizer

from utils.nltk_data import register_project_nltk_data


def _ensure_project_wordnet() -> str:
    data_dir = register_project_nltk_data()
    try:
        nltk.data.find("corpora/wordnet")
        return data_dir
    except LookupError:
        pass

    os.makedirs(data_dir, exist_ok=True)
    nltk.download("wordnet", download_dir=data_dir, quiet=True)
    nltk.download("omw-1.4", download_dir=data_dir, quiet=True)

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError as exc:
        raise LookupError(
            f"WordNet corpus is not available under project path: {data_dir}. "
            "Please download it into dataset/nltk_data before running synonym-based attacks."
        ) from exc
    return data_dir


class TextEditor:
    """Base class for text editing."""

    def __init__(self) -> None:
        pass

    def edit(self, text: str, reference=None):
        return text


def _validate_ratio(ratio: float) -> float:
    ratio = float(ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be within [0, 1], got {ratio}")
    return ratio


def _word_spans(text: str) -> list[re.Match]:
    """Return non-whitespace word spans without normalizing the source text."""
    return list(re.finditer(r"\S+", text))


def _apply_span_replacements(
    text: str,
    replacements: list[tuple[int, int, str]],
) -> str:
    """Apply non-overlapping replacements while preserving all other bytes."""
    edited = text
    for start, end, replacement in sorted(replacements, reverse=True):
        edited = edited[:start] + replacement + edited[end:]
    return edited


class WordDeletion(TextEditor):
    """Delete selected word spans without reformatting the remaining text."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)

    def edit(self, text: str, reference=None):
        spans = _word_spans(text)
        delete_count = min(
            int(round(self.ratio * len(spans))),
            len(spans),
        )
        if delete_count <= 0:
            return text
        selected = self.rng.sample(range(len(spans)), delete_count)
        return _apply_span_replacements(
            text,
            [
                (spans[index].start(), spans[index].end(), "")
                for index in selected
            ],
        )


class WordAddition(TextEditor):
    """Insert sampled words while leaving every original character intact."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)

    def edit(self, text: str, reference=None):
        spans = _word_spans(text)
        add_count = int(round(self.ratio * len(spans)))
        if not spans or add_count <= 0:
            return text

        insertions: dict[int, list[str]] = {}
        boundaries = [span.start() for span in spans] + [len(text)]
        for _ in range(add_count):
            word = self.rng.choice(spans).group(0)
            boundary = self.rng.choice(boundaries)
            if boundary == len(text):
                prefix = " " if text and not text[-1].isspace() else ""
                addition = prefix + word
            else:
                # Always separate the inserted word from the original word at
                # this boundary.  The source text itself remains byte-for-byte
                # untouched; only the insertion contributes a new space.
                addition = word + " "
            insertions.setdefault(boundary, []).append(addition)

        return _apply_span_replacements(
            text,
            [
                (offset, offset, "".join(values))
                for offset, values in insertions.items()
            ],
        )


class SynonymSubstitution(TextEditor):
    """Replace selected word spans while preserving untouched source text."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)
        _ensure_project_wordnet()

    def edit(self, text: str, reference=None):
        spans = _word_spans(text)
        synonyms_by_index: dict[int, list[str]] = {}
        for index, span in enumerate(spans):
            word = span.group(0)
            alternatives = {
                lemma.name().replace("_", " ")
                for synset in wordnet.synsets(word)
                for lemma in synset.lemmas()
                if (
                    lemma.name().replace("_", " ").lower()
                    != word.lower()
                )
            }
            if alternatives:
                synonyms_by_index[index] = sorted(alternatives)

        replace_count = min(
            int(round(self.ratio * len(spans))),
            len(synonyms_by_index),
        )
        if replace_count <= 0:
            return text
        selected = self.rng.sample(
            list(synonyms_by_index),
            replace_count,
        )
        return _apply_span_replacements(
            text,
            [
                (
                    spans[index].start(),
                    spans[index].end(),
                    self.rng.choice(synonyms_by_index[index]),
                )
                for index in selected
            ],
        )


class CopyPasteTextEditor(TextEditor):
    """Copy one word span range over another without reformatting the rest."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)

    def edit(self, text: str, reference=None):
        spans = _word_spans(text)
        if len(spans) < 2:
            return text
        span_len = min(
            max(int(round(self.ratio * len(spans))), 0),
            len(spans) - 1,
        )
        if span_len <= 0:
            return text

        max_start = len(spans) - span_len
        source_start = self.rng.randrange(max_start + 1)
        targets = [
            index
            for index in range(max_start + 1)
            if index != source_start
            and (
                index + span_len <= source_start
                or index >= source_start + span_len
            )
        ]
        if not targets:
            targets = [
                index
                for index in range(max_start + 1)
                if index != source_start
            ]
        if not targets:
            return text
        target_start = self.rng.choice(targets)

        source_end = source_start + span_len - 1
        target_end = target_start + span_len - 1
        copied = text[
            spans[source_start].start() : spans[source_end].end()
        ]
        return _apply_span_replacements(
            text,
            [
                (
                    spans[target_start].start(),
                    spans[target_end].end(),
                    copied,
                )
            ],
        )


class TruncatePromptTextEditor(TextEditor):
    """Truncate the prompt from the text."""

    def __init__(self) -> None:
        super().__init__()

    def edit(self, text: str, reference=None):
        """Truncate the prompt from the text."""
        if reference is not None:
            truncated_text = ' '.join(text.split()[len(reference.split()):])
            return truncated_text
        else:
            return text


class TruncatePromptTokenTextEditor(TextEditor):
    """Token-level prompt truncation for generation outputs."""

    def __init__(self, tokenizer=None, model_name_or_path: str | None = None, search_limit: int = 32) -> None:
        super().__init__()
        if tokenizer is None and model_name_or_path is not None:
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.tokenizer = tokenizer
        self.search_limit = int(search_limit)

    def edit(self, text: str, reference=None):
        """Truncate prompt tokens from text while preserving tokenization boundaries."""
        if reference is None or self.tokenizer is None:
            return text

        text_ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        prompt_ids = self.tokenizer(reference, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()

        if len(prompt_ids) == 0 or len(text_ids) < len(prompt_ids):
            return text

        start = None
        if text_ids[:len(prompt_ids)] == prompt_ids:
            start = len(prompt_ids)
        else:
            max_start = min(len(text_ids) - len(prompt_ids), self.search_limit)
            for idx in range(max_start + 1):
                if text_ids[idx: idx + len(prompt_ids)] == prompt_ids:
                    start = idx + len(prompt_ids)
                    break

        if start is None:
            return text

        continuation_ids = text_ids[start:]
        return self.tokenizer.decode(
            continuation_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
