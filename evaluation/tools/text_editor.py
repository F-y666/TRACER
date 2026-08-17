# Reproducibility artifact source file.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ================================================
# text_editor.py
# Description: Edit text using various techniques
# ================================================

import os
import re
import copy
import nltk
import torch
import random
import numpy as np
from typing import TYPE_CHECKING
from tqdm import tqdm
from nltk import pos_tag
from nltk.corpus import wordnet
from translate import Translator
from nltk.tokenize import word_tokenize
from nltk.tokenize import sent_tokenize
from utils.openai_utils import OpenAIAPI
from exceptions.exceptions import DiversityValueError
from transformers import T5Tokenizer, T5ForConditionalGeneration, BertTokenizer, BertForMaskedLM, AutoTokenizer

if TYPE_CHECKING:
    from evaluation.tools.oracle import QualityOracle


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
PROJECT_NLTK_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "nltk_data")


def _ensure_project_nltk_data_path() -> str:
    os.makedirs(PROJECT_NLTK_DATA_DIR, exist_ok=True)
    if PROJECT_NLTK_DATA_DIR not in nltk.data.path:
        nltk.data.path.insert(0, PROJECT_NLTK_DATA_DIR)
    return PROJECT_NLTK_DATA_DIR


def _ensure_project_wordnet() -> str:
    data_dir = _ensure_project_nltk_data_path()
    try:
        nltk.data.find("corpora/wordnet")
        return data_dir
    except LookupError:
        pass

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

class RandomWalkAttack(TextEditor):
    """
        Remove the watermark using the random walk attack (https://arxiv.org/abs/2311.04378) via black-box access to a quality oracle and a perturbaiton oracle.
        (1) Quality oracle can evaluate whether a candidate output is a high-quality response to a prompt.
        (2) Perturbation oracle can modify an output with a nontrivial probability of maintaining quality, 
            and which induces an efficiently mixing random walk on high-quality outputs.
        
        Examplar Usage: 
        '''
        model_name_or_path="meta-llama/Meta-Llama-3-70B-Instruct"
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map='auto') 
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        perturbation_oracle = AutoModelForSeq2SeqLM.from_pretrained("google/t5-v1_1-xl", device_map='auto')
        perturbation_tokenizer = AutoTokenizer.from_pretrained("google/t5-v1_1-xl")
        quality_oracle = QualityOracle(tokenizer, model, choice_granularity=5, device=device, check_quality='checker')
        span_length = 6
        attack = RandomWalkAttack(perturbation_tokenizer=perturbation_tokenizer, perturbation_oracle=perturbation_oracle,
                                  quality_oracle=quality_oracle,
                                  max_new_tokens=int(2*span_length), min_length=int(1.5*span_length), 
                                  do_sample=True, top_p=0.95, top_k=None, repetition_penalty=1.5)
        '''
    """

    def __init__(self, perturbation_tokenizer: T5Tokenizer, perturbation_oracle: T5ForConditionalGeneration, quality_oracle: 'QualityOracle',
                       device='cuda', total_steps=200, span_len=6, target_valid_steps=100, **kwargs):
        """
            Parameters:
            perturbation_tokenizer (T5Tokenizer): The tokenizer for the perturbation oracle.
            perturbation_oracle (T5ForConditionalGeneration): The perturbation oracle.
            quality_oracle (QualityOracle): The quality oracle.
            device (str): The device to use for inference.
            span_len (int): The length of the span to mask in each random walk step.
            total_steps (int): The total number of random walk steps.
            target_valid_steps (int): The target number of valid steps.
        """
        self.perturbation_tokenizer = perturbation_tokenizer
        self.perturbation_oracle = perturbation_oracle.eval()
        self.quality_oracle = quality_oracle
        self.device = device
        self.gen_kwargs = {}
        self.gen_kwargs.update(kwargs)
        
        self.span_len = span_len
        self.total_steps = total_steps
        self.target_valid_steps = target_valid_steps
        if self.quality_oracle.check_quality == 'checker':
            from gramformer import Gramformer
            self.gf = Gramformer(models = 1, use_gpu=True)

    def perturb(self, text: str):
        final_input_text = self.mask_text(text)

        # Tokenize the input
        final_input = self.perturbation_tokenizer([final_input_text], return_tensors="pt")
        final_input = {k: v.to(self.device) for k, v in final_input.items()}
        # Generate the edited text
        with torch.inference_mode():
            outputs = self.perturbation_oracle.generate(**final_input, **self.gen_kwargs)
        outputs = self.perturbation_tokenizer.batch_decode(outputs, skip_special_tokens=True)

        infilled_text = outputs[0]
        final_output_text = final_input_text.replace('<extra_id_0>', infilled_text)

        return final_output_text

    def edit(self, text: str, prompt: str, backtrack_patience: int = 100, max_attempts: int = 1000):
        """Edit the text using the T5 model."""

        original_response, n_response = text, text
        n_iter, valid_steps = 0, 0
        patience = 0
        cached_response = copy.deepcopy(n_response)
        # Process the input text in sentence windows
        pbar = tqdm(total=None)
        while n_iter < self.total_steps or valid_steps < self.target_valid_steps:
            candidate_response = self.perturb(n_response)

            candidate_response = self.grammatical_error_correction(candidate_response)
            candidate_response = self.remove_incomplete_sentences(candidate_response)
            
            if self.quality_oracle.maintain_quality(prompt, original_response, candidate_response):
                cached_response = n_response
                n_response = candidate_response
                valid_steps += 1
                if valid_steps % 10 == 0:
                    print(f"Original response: {original_response}")
                print(f"Get a better {valid_steps}-th response at step {n_iter}/{self.total_steps}: {n_response}")
                patience = 0
            else:
                patience += 1
            
            if patience > max_attempts:
                break
            elif patience > backtrack_patience:
                n_response = cached_response
                patience = 0
            
            pbar.update(1)
            n_iter += 1
        pbar.close()

        return n_response

    def grammatical_error_correction(self, text):
        sentences = sent_tokenize(text)
        corrected_sents = []
        for sent in sentences:
            corrected_sent = self.gf.correct(sent, max_candidates=1).pop()
            corrected_sents.append(corrected_sent)
        corrected_text = ' '.join(corrected_sents)
        return corrected_text

    def mask_text(self, text):
        words = text.replace('\n', ' \n').split(' ')
        if len(words) == 1:
            return text + ' <extra_id_0> '
        start = np.random.randint(0, len(words) - self.span_len)
        end = start + self.span_len
        masked_text = ' '.join(words[:start]) + ' <extra_id_0> ' + ' '.join(words[end:])
        return masked_text
    
    def contains_verb(self, sentence):
        words = word_tokenize(sentence)
        tagged_words = pos_tag(words)
        return any(tag.startswith('VB') for word, tag in tagged_words)

    def remove_incomplete_sentences(self, text):
        sentences = sent_tokenize(text)
        complete_sentences = []
        for sent in sentences:
            if sent.endswith('.') and not self.contains_verb(sent) and not bool(re.match(r'^\d+\.$', sent)):
                continue
            else:
                complete_sentences.append(sent)
        return ' '.join(complete_sentences)

    def correct_text(self, text):
        """Basic punctuation correction"""
        # Replace multiple spaces with a single space
        corrected_text = re.sub(r'\s+', ' ', text)

        # Correct spaces before commas, periods, colons, semicolons, exclamation marks, and question marks
        corrected_text = re.sub(r'\s+([,.;!?])', r'\1', corrected_text)  # Remove space before punctuation
        corrected_text = re.sub(r'([,.;!?])(?!\s)', r'\1 ', corrected_text)  # Ensure space after punctuation if missing

        # Replace multiple occurrences of punctuation marks with a single instance
        # This part targets specific punctuation marks (you can add more as needed)
        corrected_text = re.sub(r'(\.){2,}', '.', corrected_text)
        corrected_text = re.sub(r'(,){2,}', ',', corrected_text)
        corrected_text = re.sub(r'(!){2,}', '!', corrected_text)
        corrected_text = re.sub(r'(\?){2,}', '?', corrected_text)
        corrected_text = re.sub(r'(:){2,}', ':', corrected_text)
        corrected_text = re.sub(r'(;){2,}', ';', corrected_text)

        return corrected_text

class GPTParaphraser(TextEditor):
    """Paraphrase a text using the GPT model."""

    def __init__(self, openai_model: str, prompt: str, system_content: str | None = None) -> None:
        """
            Initialize the GPT paraphraser.

            Parameters:
                openai_model (str): The OpenAI model to use for paraphrasing.
                prompt (str): The prompt to use for paraphrasing.
        """
        self.openai_model = openai_model
        self.prompt = prompt
        self.system_content = system_content or "You are a helpful assistant to rewrite the text."
        self.openai_util = OpenAIAPI(
            model=self.openai_model,
            temperature=0.2,
            system_content=self.system_content,
        )

    def edit(self, text: str, reference=None):
        """Paraphrase the text using the GPT model."""
        paraphrased_text = self.openai_util.get_result(self.prompt + text)
        return paraphrased_text


class LocalLLMParaphraser(TextEditor):
    """Meaning-preserving attack using an already loaded local causal LM."""

    def __init__(self, tokenizer, model, device: str = "cuda") -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def edit(self, text: str, reference=None):
        instruction = (
            "Paraphrase the text below thoroughly while preserving every factual "
            "claim, entity, conclusion, tone, and approximately the same length. "
            "Change wording and sentence structure where possible. Return only "
            "the paraphrased text.\n\nTEXT:\n" + text
        )
        if (
            callable(getattr(self.tokenizer, "apply_chat_template", None))
            and getattr(self.tokenizer, "chat_template", None)
        ):
            encoded = self.tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "You are a faithful adversarial paraphraser.",
                    },
                    {"role": "user", "content": instruction},
                ],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        else:
            encoded = self.tokenizer(
                instruction, return_tensors="pt", add_special_tokens=True
            )
        model_device = str(next(self.model.parameters()).device)
        encoded = encoded.to(model_device)
        input_length = int(encoded["input_ids"].shape[1])
        source_length = len(
            self.tokenizer(text, add_special_tokens=False).get("input_ids", [])
        )
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max(64, min(2048, source_length * 2)),
                pad_token_id=(
                    self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else self.tokenizer.eos_token_id
                ),
            )
        decoded = self.tokenizer.batch_decode(
            output[:, input_length:], skip_special_tokens=True
        )[0].strip()
        if not decoded:
            raise RuntimeError("local paraphrasing attack returned empty text")
        return decoded


class DipperParaphraser(TextEditor):
    """Paraphrase a text using the DIPPER model."""

    def __init__(self, tokenizer: T5Tokenizer, model: T5ForConditionalGeneration, device='cuda',
                 lex_diversity: int = 60, order_diversity: int = 0, sent_interval: int = 1, **kwargs):
        """
            Paraphrase a text using the DIPPER model.

            Parameters:
                tokenizer (T5Tokenizer): The tokenizer for the DIPPER model.
                model (T5ForConditionalGeneration): The DIPPER model.
                device (str): The device to use for inference.
                lex_diversity (int): The lexical diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
                order_diversity (int): The order diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
                sent_interval (int): The number of sentences to process at a time.
        """
        self.tokenizer = tokenizer
        self.model = model.eval()
        self.device = device
        self.lex_diversity = lex_diversity
        self.order_diversity = order_diversity
        self.sent_interval = sent_interval
        self.gen_kwargs = {}
        self.gen_kwargs.update(kwargs)

        # Validate diversity settings
        self._validate_diversity(self.lex_diversity, "Lexical")
        self._validate_diversity(self.order_diversity, "Order")
    
    def _validate_diversity(self, value: int, type_name: str):
        """Validate the diversity value."""
        if value not in [0, 20, 40, 60, 80, 100]:
            raise DiversityValueError(type_name)

    def edit(self, text: str, reference: str):
        """Edit the text using the DIPPER model."""

        # Calculate the lexical and order diversity codes
        lex_code = int(100 - self.lex_diversity)
        order_code = int(100 - self.order_diversity)
        
        # Preprocess the input text
        text = " ".join(text.split())
        sentences = sent_tokenize(text)
        
        # Preprocess the reference text
        prefix = " ".join(reference.replace("\n", " ").split())
        
        output_text = ""
        
        # Process the input text in sentence windows
        for sent_idx in range(0, len(sentences), self.sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + self.sent_interval])
            
            # Prepare the input for the model
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"
            
            # Tokenize the input
            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.to(self.device) for k, v in final_input.items()}
            
            # Generate the edited text
            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **self.gen_kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            
            # Update the prefix and output text
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text


class WordDeletion(TextEditor):
    """Delete words randomly from the text."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        """
            Initialize the word deletion editor.

            Parameters:
                ratio (float): The ratio of words to delete.
        """
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)

    def edit(self, text: str, reference=None):
        """Delete words randomly from the text."""

        # Handle empty string input
        if not text:  
            return text

        word_list = text.split()
        delete_count = min(int(round(self.ratio * len(word_list))), len(word_list))
        if delete_count <= 0:
            return text

        delete_indices = set(self.rng.sample(range(len(word_list)), delete_count))
        edited_words = [
            word for idx, word in enumerate(word_list)
            if idx not in delete_indices
        ]

        # Join the words back into a single string
        deleted_text = ' '.join(edited_words)

        return deleted_text


class WordAddition(TextEditor):
    """Insert words sampled from the original text."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)

    def edit(self, text: str, reference=None):
        if not text:
            return text

        word_list = text.split()
        add_count = int(round(self.ratio * len(word_list)))
        if add_count <= 0:
            return text

        edited_words = list(word_list)
        for _ in range(add_count):
            inserted_word = self.rng.choice(word_list)
            insert_index = self.rng.randrange(len(edited_words) + 1)
            edited_words.insert(insert_index, inserted_word)

        return ' '.join(edited_words)


class SynonymSubstitution(TextEditor):
    """Randomly replace words with synonyms from WordNet."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        """
            Initialize the synonym substitution editor.

            Parameters:
                ratio (float): The ratio of words to replace.
        """
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)
        _ensure_project_wordnet()

    def edit(self, text: str, reference=None):
        """Randomly replace words with synonyms from WordNet."""
        words = text.split()
        num_words = len(words)
        
        # Dictionary to cache synonyms for words
        word_synonyms = {}

        # First pass: Identify replaceable words and cache their synonyms
        replaceable_indices = []
        for i, word in enumerate(words):
            if word not in word_synonyms:
                synonyms = [syn for syn in wordnet.synsets(word) if len(syn.lemmas()) > 1]
                word_synonyms[word] = synonyms
            if word_synonyms[word]:
                replaceable_indices.append(i)

        # Calculate the number of words to replace
        num_to_replace = min(int(round(self.ratio * num_words)), len(replaceable_indices))

        # Randomly select words to replace
        if num_to_replace > 0:
            indices_to_replace = self.rng.sample(replaceable_indices, num_to_replace)
        
            # Perform replacement
            for i in indices_to_replace:
                synonyms = word_synonyms[words[i]]
                chosen_syn = self.rng.choice(synonyms)
                new_word = self.rng.choice(chosen_syn.lemmas()[1:]).name().replace('_', ' ')
                words[i] = new_word

        # Join the words back into a single string
        replaced_text = ' '.join(words)

        return replaced_text


class CopyPasteTextEditor(TextEditor):
    """Copy a span of words and overwrite another span with it."""

    def __init__(self, ratio: float, seed: int | None = None) -> None:
        self.ratio = _validate_ratio(ratio)
        self.rng = random.Random(seed)

    def edit(self, text: str, reference=None):
        if not text:
            return text

        word_list = text.split()
        if len(word_list) < 2:
            return text

        span_len = int(round(self.ratio * len(word_list)))
        span_len = min(max(span_len, 0), len(word_list) - 1)
        if span_len <= 0:
            return text

        max_start = len(word_list) - span_len
        source_start = self.rng.randrange(max_start + 1)

        non_overlap_targets = [
            idx
            for idx in range(max_start + 1)
            if idx != source_start and (
                idx + span_len <= source_start or idx >= source_start + span_len
            )
        ]
        if non_overlap_targets:
            target_start = self.rng.choice(non_overlap_targets)
        else:
            candidate_targets = [
                idx for idx in range(max_start + 1) if idx != source_start
            ]
            if not candidate_targets:
                return text
            target_start = self.rng.choice(candidate_targets)

        copied_words = word_list[source_start: source_start + span_len]
        edited_words = list(word_list)
        edited_words[target_start: target_start + span_len] = copied_words
        return ' '.join(edited_words)


class PureWordDeletion(TextEditor):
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


class PureWordAddition(TextEditor):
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


class PureSynonymSubstitution(TextEditor):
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


class PureCopyPasteTextEditor(TextEditor):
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


class ContextAwareSynonymSubstitution(TextEditor):
    """Randomly replace words with synonyms from WordNet based on the context."""

    def __init__(self, ratio: float, tokenizer: BertTokenizer, model: BertForMaskedLM, device='cuda') -> None:
        """
        Initialize the context-aware synonym substitution editor.

        Parameters:
            ratio (float): The ratio of words to replace.
            tokenizer (BertTokenizer): Tokenizer for BERT model.
            model (BertForMaskedLM): BERT model for masked language modeling.
            device (str): Device to run the model (e.g., 'cuda', 'cpu').
        """
        self.ratio = ratio
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        _ensure_project_wordnet()
    
    def _get_synonyms_from_wordnet(self, word: str):
        """ Return a list of synonyms for the given word using WordNet. """
        synonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_', ' '))
        return list(synonyms)

    def edit(self, text: str, reference=None):
        """Randomly replace words with synonyms from WordNet based on the context."""
        words = text.split()
        num_words = len(words)
        replaceable_indices = []

        for i, word in enumerate(words):
            if self._get_synonyms_from_wordnet(word):
                replaceable_indices.append(i)

        num_to_replace = int(min(self.ratio, len(replaceable_indices) / num_words) * num_words)
        indices_to_replace = random.sample(replaceable_indices, num_to_replace)

        real_replace = 0

        for i in indices_to_replace:
            # Create a sentence with a [MASK] token
            masked_sentence = words[:i] + ['[MASK]'] + words[i+1:]
            masked_text = " ".join(masked_sentence)
            
            # Use BERT to predict the token for [MASK]
            inputs = self.tokenizer(masked_text, return_tensors='pt', padding=True, truncation=True).to(self.device)
            mask_position = torch.where(inputs["input_ids"][0] == self.tokenizer.mask_token_id)[0].item()

            with torch.no_grad():
                outputs = self.model(**inputs)

            predictions = outputs.logits[0, mask_position]
            predicted_indices = torch.argsort(predictions, descending=True)
            predicted_tokens = self.tokenizer.convert_ids_to_tokens(predicted_indices[0:1])
            words[i] = predicted_tokens[0]
            real_replace += 1
        
        replaced_text = ' '.join(words)

        return replaced_text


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


class TruncateTaskTextEditor(TextEditor):
    """Truncate the task description from the text, used in code generation."""

    def __init__(self) -> None:
        super().__init__()

    def edit(self, text: str, reference=None):
        """Truncate the task description from the text."""
        if reference is not None:
            truncated_text = text[len(reference):]
            return truncated_text
        else:
            return text
        

class CodeGenerationTextEditor(TextEditor):
    """Process the code generation output, removing the extra parts."""

    def __init__(self) -> None:
        super().__init__()

    def edit(self, text: str, reference=None):
        """Process the code generation output, removing the extra parts."""
        text = text.lstrip("\n")
        text = text.split("\n\n")[0]
        return text


class BackTranslationTextEditor(TextEditor):
    """Translate text from source language to intermediary language, then back to the source language."""

    def __init__(self,
                 translate_to_intermediary = Translator(from_lang="en", to_lang="zh").translate,
                 translate_to_source = Translator(from_lang="zh", to_lang="en").translate) -> None:
        """
        Initialize the back translation editor.

        Parameters:
            translate_to_intermediary (function): The function to translate text to the intermediary language.
            translate_to_source (function): The function to translate text to the source language.
        """
        super().__init__()
        self.translate_to_source = translate_to_source
        self.translate_to_intermediary = translate_to_intermediary

    def edit(self, text: str, reference=None):
        intermediary_text = self.translate_to_intermediary(text)
        edit_result = self.translate_to_source(intermediary_text)
        return edit_result
